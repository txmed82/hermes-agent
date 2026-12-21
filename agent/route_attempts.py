"""Ordered record of the provider routes one run tried, and why each one was left.

The fallback walk (``chat_completion_helpers.try_activate_fallback``) appends the route it is
leaving and every chain entry it passes over; the cron scheduler prepends routes its own
pre-agent resolution skipped. When a cron run still fails, the owner's notice names exactly
which providers were tried instead of only the last error. In-memory only, bounded, and never
allowed to break the walk that writes it.
"""

from __future__ import annotations

import logging
from typing import Any, Iterable, Optional

logger = logging.getLogger(__name__)

_ATTR = "_route_attempts"
_MAX_ATTEMPTS = 32

# Short plain words per classified reason; anything else reads as the reason with spaces.
_OUTCOME_WORDS = {
    "billing": "out of credits",
    "rate_limit": "rate limited",
    "upstream_rate_limit": "rate limited upstream",
    "auth": "sign-in failed",
    "auth_permanent": "sign-in failed",
    "overloaded": "overloaded",
    "server_error": "server error",
    "timeout": "unreachable",
    "model_not_found": "model not available",
    "model_entitlement": "model not included in the plan",
}


def outcome_words(reason: Any) -> str:
    """Plain words for a ``FailoverReason`` (or its value), else the given text."""
    value = getattr(reason, "value", reason)
    text = str(value or "").strip()
    return _OUTCOME_WORDS.get(text, text.replace("_", " ") or "failed")


def record_route_attempt(agent: Any, provider: Any, model: Any, outcome: Any) -> None:
    """Append ``provider/model -> outcome`` to the agent's ledger (consecutive duplicates collapse)."""
    try:
        entry = {
            "provider": str(provider or "").strip(),
            "model": str(model or "").strip(),
            "outcome": outcome_words(outcome),
        }
        if not entry["provider"] and not entry["model"]:
            return
        ledger = getattr(agent, _ATTR, None)
        if not isinstance(ledger, list):
            ledger = []
            setattr(agent, _ATTR, ledger)
        for existing in ledger:
            if (existing["provider"], existing["model"]) == (entry["provider"], entry["model"]):
                # A re-walk visits the same routes again: keep one entry per route, first-tried
                # order, latest outcome, so the ledger stays as long as the chain.
                existing["outcome"] = entry["outcome"]
                return
        if len(ledger) < _MAX_ATTEMPTS:
            ledger.append(entry)
    except Exception:  # a diagnostics ledger must never break the fallback walk
        logger.debug("route attempt not recorded", exc_info=True)


def route_attempts(agent: Any) -> list[dict[str, str]]:
    """A copy of the agent's ledger (empty when none was recorded)."""
    ledger = getattr(agent, _ATTR, None) if agent is not None else None
    return [dict(e) for e in ledger] if isinstance(ledger, list) else []


def describe_route_attempts(attempts: Iterable[dict[str, Any]]) -> str:
    """``"google-ai-ultra/gemini-4-neon (out of credits), spark/GLM-5.3-Flash (rate limited)"``.

    The same route recorded twice (left, re-walked, left again) is named once, in the order it
    was first tried, with its latest outcome, so the line reads as the set of providers tried."""
    latest: dict[str, str] = {}
    for entry in attempts or ():
        if not isinstance(entry, dict):
            continue
        provider = str(entry.get("provider") or "").strip()
        model = str(entry.get("model") or "").strip()
        label = "/".join(part for part in (provider, model) if part)
        if not label:
            continue
        latest[label] = str(entry.get("outcome") or "failed")
    return ", ".join(f"{label} ({outcome})" for label, outcome in latest.items())


def last_route(attempts: Iterable[dict[str, Any]]) -> Optional[tuple[str, str]]:
    """``(provider, model)`` of the newest entry, or None."""
    items = [e for e in attempts or () if isinstance(e, dict)]
    if not items:
        return None
    return str(items[-1].get("provider") or ""), str(items[-1].get("model") or "")
