"""Per-call deadline floors and the tool-authorization gate.

A tool that declares how long one call may block (``ToolEntry.deadline_floor``) has the executor's
generic deadline raised to clear it. The concurrent authorization gate serializes approval prompts
and bounds its lock acquire by the same human-wait ceiling.
"""

import json
import logging
import threading
from typing import Any

from agent.display import redact_tool_args_for_display as _redact_tool_args_for_display
from agent.interrupt_control import _ic_worker_tids, cancellation_cause

logger = logging.getLogger(__name__)

# A tool that declares a per-call budget (ToolEntry.deadline_floor) gets the generic deadline
# raised to it plus this grace, so the tool's OWN timeout is the one that fires: it returns the
# partial output and exit code it collected, where the generic guard discards both and reports
# only ``tool_timeout``.
_DECLARED_DEADLINE_GRACE_S = 5.0


def declared_deadline_floor(name: str, args: dict) -> float | None:
    """Lower bound this call's deadline must clear, from the tool's own declaration."""
    from tools.registry import registry

    floor = registry.get_deadline_floor(name, args)
    return None if floor is None else floor + _DECLARED_DEADLINE_GRACE_S


def deadline_with_floor(generic: float | None, floor: float | None) -> float | None:
    """Raise *generic* to *floor*. A disabled generic deadline (``None``) stays unbounded —
    a floor only ever lengthens a deadline, it never introduces one."""
    if generic is None or floor is None:
        return generic
    return max(generic, floor)


def batch_deadline(generic: float | None, parsed_calls) -> float | None:
    """One deadline covers a whole concurrent batch, so it has to clear the longest budget any
    member declared — otherwise one slow-but-valid call takes every sibling down with it."""
    for call in parsed_calls:
        if call.parse_error is None:
            generic = deadline_with_floor(generic, declared_deadline_floor(call.name, call.args))
    return generic


# Fallback only; the effective bound derives from approvals.timeout (_authorization_gate_lock_timeout).
_AUTHORIZATION_GATE_LOCK_TIMEOUT_S = 360.0


def _authorization_gate_lock_timeout() -> float:
    """Authorization-lock bound = ``approval.human_wait.human_wait_ceiling`` (approval timeout +
    margin, capped so it can't overflow Lock.acquire): never break serialization while a
    prompt is answerable, never let a wedged holder park workers forever. Deliberately NOT
    min()'d with the fallback so the gate never gives up early.

    Delegates to ``approval.human_wait.human_wait_ceiling`` — the same bound that clamps a human-wait window's
    deadline contribution — so the two can't drift. Long enough that serialization is never broken while a
    legitimate approval prompt is still answerable; short enough that a wedged holder (hanging
    ``pre_tool_call`` plugin, dead approval client) cannot park other workers forever (#79719). Resolved
    once per gate (per batch), so a mid-process ``approvals.timeout`` change applies from the next batch.
    """
    try:
        from approval.human_wait import human_wait_ceiling

        # human_wait_ceiling is platform-safety-capped (agent/deadline.py MAX_SAFE_TIMEOUT_S): a huge
        # approvals.timeout can no longer overflow Lock.acquire's time_t on macOS (#83220). Deliberately NOT
        # min()'d with _AUTHORIZATION_GATE_LOCK_TIMEOUT_S — the gate must never give up while a legitimate
        # approval prompt is still answerable (#79719), so a configured approvals.timeout above 360s must
        # extend the gate.
        return human_wait_ceiling()
    except Exception:
        return _AUTHORIZATION_GATE_LOCK_TIMEOUT_S


class _ConcurrentToolAuthorizationGate:
    """Serialize policy prompts and exclude human approval waits from batch deadlines.

    The acquire is BOUNDED: on expiry the worker prompts unserialized rather than starving
    the batch behind a wedged plugin/approval client. Exclusion is measured at the SOURCE
    of the human wait (``approval.gate.human_wait_seconds``), NOT as gate residency —
    residency-based exclusion let a wedged plugin keep the deadline from ever firing.

    Serialization keeps concurrent approval prompts from interleaving on the user's screen. The acquire is
    BOUNDED: a worker wedged inside the gate (a hanging ``pre_tool_call`` plugin, or an approval round-trip
    to a client that went away) must not park every other worker forever. On expiry the worker runs its
    prompt unserialized — worst case is interleaved prompts, strictly better than permanent starvation (same
    tradeoff as the start-order gate, #79705).
    Gate residency is arbitrary code — using it as the exclusion signal let a wedged plugin grow the
    exclusion 1:1 with wall clock, keeping the batch deadline's ``remaining`` constant so it never fired and
    the turn hung forever (#79719). A wedged plugin now contributes nothing to the exclusion and the batch
    times out normally, while a genuine approval wait (which can legitimately exceed any fixed bound) is
    still excluded in full.
    """

    def __init__(self, *, lock_timeout: float | None = None, session_key: str | None = None) -> None:
        self._serialization_lock = threading.Lock()
        self._lock_timeout = _authorization_gate_lock_timeout() if lock_timeout is None else lock_timeout
        self._session_key = session_key
        if self._session_key is None:
            # Snapshot on the SUBMITTING thread: excluded_seconds() is polled from the
            # batch wait loop, whose context may differ from the workers'.
            try:
                from approval.context import get_current_session_key

                self._session_key = get_current_session_key()
            except Exception:
                logger.debug(
                    "authorization gate could not snapshot the session key; "
                    "human-wait exclusion will re-resolve it at poll time",
                    exc_info=True,
                )
        self._baseline_wait_seconds = self._human_wait_seconds()

    def _human_wait_seconds(self) -> float:
        try:
            from approval.human_wait import human_wait_seconds

            return human_wait_seconds(self._session_key)
        except Exception:
            return 0.0

    def run(self, callback):
        if not self._serialization_lock.acquire(timeout=self._lock_timeout):
            # Deterministic failure (bad command, non-MCP URL, 401/403): every retry hits the same wall.
            # Park immediately instead of burning the retry ladder and spamming N identical warnings
            # (#65673). Auth failures park here too rather than returning. Returning ends the run task, and
            # with it the only listener on ``_reconnect_event`` — so a 401 on the very first connect left
            # the server unrevivable for the life of the process, even after the user re-authenticated with
            # ``hermes mcp login``. Parking keeps the task alive so the 300s self-probe (and an explicit
            # /mcp refresh) can pick up fresh tokens.
            logger.warning(
                "authorization gate lock not acquired after %.1fs "
                "(holder wedged in a pre_tool_call plugin or approval "
                "round-trip?); running prompt unserialized",
                self._lock_timeout,
            )
            return callback()
        try:
            return callback()
        finally:
            self._serialization_lock.release()

    def excluded_seconds(self) -> float:
        """Return human-approval wait seconds accrued since the batch started."""
        return max(0.0, self._human_wait_seconds() - self._baseline_wait_seconds)


def _preempt_deferred_for_human_prompt(agent) -> bool:
    """True when the preempting tool thread is now parked on a pending approval/clarify prompt.

    Pending prompts keep their existing handling: drop the preempt flag so the tool runs to its
    normal result and the buffered steer lands at the next boundary (a prompt may also have been
    published between steer()'s check and this poll)."""
    if not getattr(agent, "_preempt_requested", False):
        return False
    waits = getattr(agent, "_steer_waits_for_human", None)
    try:
        if callable(waits) and waits():
            agent._preempt_requested = False
            from approval.human_wait import human_prompt_waiting_thread_ids
            from tools.context import consume_yield
            waiting = set(human_prompt_waiting_thread_ids())
            tids = set(_ic_worker_tids(agent))
            execution_tid = getattr(agent, "_execution_thread_id", None)
            if execution_tid is not None:
                tids.add(execution_tid)
            for tid in tids & waiting:
                consume_yield(tid)  # only parked threads: leave other workers' yield handoff intact
            return True
    except Exception:
        logger.debug("human-prompt preempt check failed", exc_info=True)
    return False


def _preempted_tool_message(function_name: str, function_args: Any) -> str:
    """The tool result a busy=steer preemption leaves for a call it stopped waiting on."""
    safe_args = _redact_tool_args_for_display(function_name, function_args or {}) or function_args or {}
    try:
        detail = json.dumps(safe_args, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        detail = str(safe_args)
    if len(detail) > 160:
        detail = detail[:160] + "..."
    if function_name == "delegate_task":
        return (
            "[Tool execution cancelled — delegate_task was cut off because the user sent a new message. "
            "The delegated subagents are still running in the background; their result is not included in this "
            "tool call (check them with delegate_task action='list'). Answer the user's new message first; "
            "wait for or retry this work only if it still makes sense.]"
        )
    return (
        f"[Tool execution cancelled — {function_name} was cut off because the user sent a new message. "
        f"The call was still in progress ({detail}); its result is not included. "
        f"Answer the user's new message first; resume or retry this work only if it still makes sense.]"
    )


def _preempted_unfinished_result(agent, ref, started: bool) -> tuple[str, dict, str]:
    """Cancelled result for a preempted batch slot: skipped wording for a never-started call,
    the cut-off in-progress wording and unknown effects for one that had started."""
    if started:
        function_result = _preempted_tool_message(ref.name, ref.args)
        error_message = "Tool execution cancelled: a new user message arrived"
        effect_disposition = "unknown"
    else:
        function_result = (f"[Tool execution skipped — {ref.name} was not started. "
                           f"A new user message arrived; respond to it first.]")
        error_message = "Tool execution skipped: a new user message arrived"
        effect_disposition = "none"
    outcome = dict(status="cancelled", error_type="tool_preempted", error_message=error_message,
                   cancellation=cancellation_cause(agent, started=started))
    return function_result, outcome, effect_disposition
