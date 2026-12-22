"""Per-turn controls, supplied by trusted host code, never from model or connector metadata."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math
import time
from typing import Callable, TypeVar

from agent.deadline import run_bounded_sync

_T = TypeVar("_T")

WITHHELD_REPLY = "The reply was withheld because it did not pass turn validation."
TIMEOUT_REPLY = "The turn timed out before a validated reply could be delivered."
UNSUPPORTED_REPLY = "This runtime does not support governed turns."


@dataclass(frozen=True, slots=True, kw_only=True)
class GovernedTurn:
    validate: Callable[[str], bool]
    deadline: float
    allowed_tools: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not callable(self.validate) or not math.isfinite(self.deadline):
            raise ValueError("a validator and finite monotonic deadline are required")
        tools = frozenset(self.allowed_tools)
        if any(not isinstance(name, str) or not name for name in tools):
            raise ValueError("allowed tools must have explicit names")
        object.__setattr__(self, "allowed_tools", tools)

    @classmethod
    def from_arrival(cls, *, received_at: float | None, timeout: float, **kwargs) -> GovernedTurn:
        """Use the host monotonic arrival clock; an unprovable arrival is already expired."""
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("a finite positive timeout is required")
        known = received_at is not None and math.isfinite(received_at) and received_at <= time.monotonic()
        return cls(deadline=received_at + timeout if known and received_at is not None else 0.0, **kwargs)

    def remaining(self) -> float:
        return max(0.0, self.deadline - time.monotonic())

    def check_reply(self, text: object) -> GovernedReply:
        remaining = self.remaining()
        if not remaining:
            return GovernedReply(TIMEOUT_REPLY)
        if not isinstance(text, str) or not text.strip():
            return GovernedReply(WITHHELD_REPLY)
        try:
            result = run_bounded_sync(lambda: self.validate(text), timeout=remaining,
                                      label="governed turn validation")
        except (Exception, SystemExit):
            return GovernedReply(WITHHELD_REPLY if self.remaining() else TIMEOUT_REPLY)
        if result.timed_out or not self.remaining():
            return GovernedReply(TIMEOUT_REPLY)
        return GovernedReply(text, self.deadline) if result.value is True else GovernedReply(WITHHELD_REPLY)


class GovernedReply(str):
    """Process-local final text and its send deadline, not a model-controlled directive."""

    deadline: float | None

    def __new__(cls, text: str, deadline: float | None = None):
        reply = super().__new__(cls, text)
        reply.deadline = deadline
        return reply


def unexpired_reply(reply):
    """At a presentation boundary, never offer a model reply past its cutoff."""
    if isinstance(reply, GovernedReply) and reply.deadline is not None and time.monotonic() >= reply.deadline:
        return GovernedReply(TIMEOUT_REPLY)
    return reply


_current: ContextVar[GovernedTurn | None] = ContextVar("governed_turn", default=None)
_tool_boundary: ContextVar[GovernedTurn | None] = ContextVar("governed_tool_boundary", default=None)


def current_governed_turn() -> GovernedTurn | None:
    return _current.get()


@contextmanager
def governed_turn_scope(policy: GovernedTurn | None):
    token = _current.set(policy)
    try:
        yield
    finally:
        _current.reset(token)


def governed_tool_refusal(name: str) -> str | None:
    policy = current_governed_turn()
    if policy is None:
        return None
    if not policy.remaining():
        return "The governed turn deadline expired."
    if name == "clarify":
        return "Interactive clarification is not available on governed turns."
    if name not in policy.allowed_tools:
        return "This tool is not authorized for the governed turn."
    return None


def run_governed_tool(name: str, execute: Callable[[], _T]) -> _T | str:
    """Bound the result wait; approved tools must independently bound their I/O and effects."""
    policy = current_governed_turn()
    if policy is None:
        return execute()
    from tools.registry import tool_error

    refusal = governed_tool_refusal(name)
    if refusal:
        return tool_error(refusal)
    remaining = policy.remaining()
    if remaining and _tool_boundary.get() is policy:
        return execute()  # nested dispatch is already waiting on the same outer bound
    if remaining:
        token = _tool_boundary.set(policy)
        try:
            result = run_bounded_sync(execute, timeout=remaining, label=f"governed tool {name}")
        finally:
            _tool_boundary.reset(token)
        if not result.timed_out and policy.remaining():
            return result.value
    return tool_error("The governed turn deadline expired.")
