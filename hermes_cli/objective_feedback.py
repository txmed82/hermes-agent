"""Read-only diagnostics for an objective refusal. No payload text leaves this module."""
from __future__ import annotations

import logging
import sqlite3

from agent.delegation_context import owned_kanban_task
from hermes_cli import objectives


UNCONFIRMED = "Cannot confirm objective completion or claim. Stop and reconcile with kanban_show before any further action."


def failure(exc):
    # Preserve the mixed-version reader diagnostic, never echo exception text.
    incompatible = ("incompatible PR acceptance modules; reconcile this live attempt "
                    "in a fresh process before retrying completion")
    if type(exc) is ValueError and exc.args == (incompatible,):
        return incompatible
    # Only fixed categories: tracebacks, paths and exception values may all contain private data.
    category = {sqlite3.OperationalError: "database operation", ValueError: "validation",
                RuntimeError: "runtime", AttributeError: "attribute"}.get(type(exc), "unexpected")
    logging.getLogger(__name__).error("objective completion failed (%s)", category)
    return "Completion failed; cannot confirm the outcome. Stop and reconcile with kanban_show."


def _detail(state):
    # A challenge can fail after a continue. Conversely, challenged remains
    # true on later turns, so an explicit completion error takes precedence.
    wait, judged = state["wait"], state["judged"]
    if wait == "judge_error":
        if judged == {"verdict": "error"}:
            return "No valid whole-outcome verdict (judge_error). Stop for reconciliation."
        if state["challenged"] is True:
            return ("The stall challenge returned no valid plan (judge_error). Stop for reconciliation. "
                    + objectives.CHALLENGE_LIMITS)
    if wait == "invalid_checkpoint":
        return "Invalid checkpoint. Stop for reconciliation. " + objectives.CHECKPOINT_LIMITS
    if wait == "needs_input" and judged == {"verdict": "blocked"}:
        return "The judge blocked the whole outcome (needs_input). Stop for reconciliation."
    if wait:
        return "The objective is on hold. Stop and check kanban_show for the current wait."
    if judged == {"verdict": "pending"}:
        return "Whole-outcome judgment is pending. Do not resubmit; reconcile with kanban_show."
    if judged == {"verdict": "continue"}:
        return ("The judge did not accept the whole outcome (continue) despite verified criterion receipts. "
                "Return a checkpoint for a new read-only check within the original limits or a stop. "
                f"Do not resubmit the report. {objectives.CHECKPOINT_LIMITS}")
    if judged is False:
        return ("No judgment recorded. Check metadata.objective, the endpoint and required proof against "
                "the frozen contract. A report is not evidence.")
    if isinstance(judged, dict) and judged.get("verdict") == "done":
        return "A verdict alone does not complete the task. Check proof revalidation and current state before proceeding."
    return None


def snapshot(conn, tid, run, *, expected=None):
    # One SQLite view of the claim, contract and checkpoint. Never carry a
    # transaction into completion or repeat verification to explain a refusal.
    if conn.in_transaction or type(run) is not int or owned_kanban_task() != tid:
        return None
    try:
        with conn:
            conn.execute("BEGIN")
            state = objectives.status(conn, tid)
            if (not state or state["run_id"] != run or not state["attempt_sha256"]
                    or state["wait"] == "stale" or state["remaining_seconds"] <= 0
                    or not objectives._match_claim(conn, tid, run, state)):
                return None
            identity = (state["attempt_sha256"], state["turn"])
            if expected is None:
                return identity
            if identity != expected:
                return None
            detail = _detail(state)
            if not detail:
                return None
            if any("ci" in item for item in state["contract"]["criteria"].values()):
                detail += (" Omit CI criteria from metadata.objective.evidence. Only the named checks count for "
                           "those criteria; attachment IDs cannot prove separate offline QA.")
            return detail
    except Exception:  # health: allow BLE001 -- diagnostic boundary: never expose private board errors, even in logs
        return None


def refusal(conn, task, run, before):
    if task and task.status == "done":
        return "Task already complete. Do not resubmit; check kanban_show for the recorded result."
    if task and run is not None and task.current_run_id != run:
        return "Completion refused: stale run. Stop; this claim is no longer current."
    current = snapshot(conn, task.id, run, expected=before) if task and before else None
    if not current:
        return UNCONFIRMED
    # A concurrent or repeated submission can see a prior decision. Describe
    # the current turn, not necessarily a new evaluation of this tool call.
    return "Objective completion refused. Current turn: " + current
