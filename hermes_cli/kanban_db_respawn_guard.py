"""Respawn guard: the per-card decision whether a ready/review task may be
re-spawned on this tick.

Split out of ``hermes_cli.kanban_db_dispatch``; origin-resident helpers are
reached late-bound via ``_kb`` (import-cycle breaking) so monkeypatching
``kanban_db.<name>`` keeps working. ``kanban_db_dispatch`` re-imports
:func:`check_respawn_guard` at the bottom of the module — callers and tests
keep reading/patching ``kanban_db_dispatch.check_respawn_guard``.
"""

from __future__ import annotations

import os
import re
import sqlite3
import time
from dataclasses import dataclass
from typing import Any
from typing import Iterator
from typing import Optional

from hermes_cli.kanban_pr_acceptance import _PR

# Patterns in a failed run's recorded error that indicate a quota / auth
# blocker. These errors won't resolve by retrying immediately — auto-block
# instead. The auth family is a curated list, not an open `auth\w*` stem: that
# stem also matched ordinary English words like "author"/"authored"/
# "authoring"/"authoritative" in worker progress prose, parking a healthy card
# forever (#117009).
_RESPAWN_BLOCKER_RE = re.compile(
    r"\b(quota|rate[\s_\-]?limit|429|403|"
    r"auth|authenticat(?:e|es|ed|ing|ion)|authoriz(?:e|es|ed|ing|ation)|"
    r"authoris(?:e|es|ed|ing|ation)|authz|"
    r"unauthorized|forbidden|billing|subscription|"
    r"access[\s_]denied|permission[\s_]denied|"
    r"invalid[\s_]api[\s_]key)\b",
    re.IGNORECASE,
)

# Within this window a completed run counts as "recent proof"; don't re-spawn.
_RESPAWN_GUARD_SUCCESS_WINDOW = 3600  # 1 hour

# Within this window a GitHub PR URL in a comment blocks re-spawn.
_RESPAWN_GUARD_PR_WINDOW = 86400  # 24 hours

_RESPAWN_GUARD_PR_URL_RE = re.compile(
    r"https?://github\.com/[^/\s]+/[^/\s]+/pull/\d+",
    re.IGNORECASE,
)


def _last_implementation(conn: sqlite3.Connection, task_id: str) -> Optional[sqlite3.Row]:
    """Only a claimed implementation counts, never a synthetic handoff or reviewer run."""
    for row in conn.execute(
        "SELECT r.id, r.profile, r.started_at, r.ended_at, r.worker_pid, r.worker_started_at, "
        "r.outcome, e.payload FROM task_events e "
        "LEFT JOIN task_runs r ON r.task_id = e.task_id AND r.id = e.run_id "
        "WHERE e.task_id = ? AND e.kind = 'claimed' ORDER BY e.id DESC LIMIT 20", (task_id,),
    ):
        claim = _kb._json_dict(row["payload"])
        if not row["id"] or claim.get("run_id") != row["id"] or row["ended_at"] is None:
            return None
        if claim.get("source_status", "ready") == "ready":
            return row
        if claim.get("source_status") != "review":
            return None
    return None


def review_implementer(conn, task_id, task, reviewer):
    """A release clears current_run_id, not authorship. Never infer self-review from assignment."""
    if task["current_run_id"] is not None:
        row = conn.execute(
            "SELECT profile FROM task_runs WHERE task_id = ? AND id = ?",
            (task_id, task["current_run_id"]),
        ).fetchone()
    else:
        row = _last_implementation(conn, task_id)
    if row and row["profile"]:
        return row["profile"]
    return task["assignee"] if task["assignee"] != reviewer else None


@dataclass(frozen=True)
class _PRComment:
    id: int
    body: str
    author: str
    stamp: int | None
    guard_time: int


def _recent_pr(conn, task_id, now) -> _PRComment | None:
    # Bind consent to insertion order even on a clock rollback. Preserve the
    # maximum timestamp for traditional handoffs and fail closed on bad dates.
    latest = None
    guard_time = 0
    for stamp, row in _rows_since(conn, "task_comments", task_id, now - _RESPAWN_GUARD_PR_WINDOW,
                                  cols=", id, body, author", unreadable=now):
        if _RESPAWN_GUARD_PR_URL_RE.search(_kb._lossy_text(row["body"]) or ""):
            guard_time = max(guard_time, stamp)
            if latest is None or row["id"] > latest["id"]:
                latest = row
    if latest is None:
        return None
    return _PRComment(latest["id"], _kb._lossy_text(latest["body"]), latest["author"],
                      _kb._to_epoch(latest["created_at"]), guard_time)


def _posted_during_run(comment, prior, start, end):
    return (comment and comment.author == prior["profile"] and start is not None and end is not None
            and comment.stamp is not None and start <= comment.stamp <= end)


def _release_owner(conn, task_id, run_id, url, comment):
    """The very next claim after a claimed implementation's dependency release only."""
    match = _PR.fullmatch(url)
    row = conn.execute(
        "SELECT assignee, completion_contract FROM tasks WHERE id = ? AND status = 'ready' "
        "AND claim_lock IS NULL AND current_run_id IS NULL AND worker_pid IS NULL "
        "AND claim_expires IS NULL AND block_kind = 'dependency' "
        "AND NOT EXISTS (SELECT 1 FROM task_runs WHERE task_id = tasks.id "
        "AND (ended_at IS NULL OR id > ?))", (task_id, run_id),
    ).fetchone()
    if not row or not match or not row["assignee"] or not _kb._parents_satisfied(conn, task_id):
        return None
    if row["completion_contract"] not in (None, "local-only", match[1], url):
        return None
    prior = _last_implementation(conn, task_id)
    if not prior or prior["id"] != run_id or prior["profile"] != row["assignee"] or prior["outcome"] != "blocked":
        return None
    # Comment attribution is corroboration, not authority: the operator
    # supplies both the verified URL and the claimed run that posted it.
    start, end = _kb._to_epoch(prior["started_at"]), _kb._to_epoch(prior["ended_at"])
    if not _posted_during_run(comment, prior, start, end):
        return None
    if prior["worker_pid"] and _kb._worker_alive(prior["worker_pid"], prior["worker_started_at"]):
        return None
    events = conn.execute(
        "SELECT kind, run_id, payload FROM task_events WHERE task_id = ? AND kind IN "
        "('promoted','dependency_wait','claimed','status','unblocked','block_loop_detected',"
        "'review_requested','review_reopened','changes_requested','gave_up','blocked','reclaimed') "
        "ORDER BY id DESC LIMIT 2", (task_id,),
    ).fetchall()
    if len(events) != 2 or events[0]["kind"] != "promoted" or events[1]["kind"] != "dependency_wait":
        return None
    wait = _kb._json_dict(events[1]["payload"])
    if events[1]["run_id"] == run_id and wait.get("kind") == "dependency" and wait.get("source_status") == "ready":
        return row["assignee"]
    return None


def _matches_pr(comment, url):
    if not comment or not isinstance(url, str):
        return False
    matches = list(_RESPAWN_GUARD_PR_URL_RE.finditer(comment.body))
    return bool(matches) and all(
        m[0] == url and re.match(r"(?:$|[\s.,;:!?)\]>`#])", m.string[m.end():]) for m in matches
    )


def continue_pr(conn: sqlite3.Connection, task_id: str, *, url: str, run_id: int, reason: str, actor: str) -> None:
    """Operator attests to the existing PR. No remote I/O or changes to lifecycle state."""
    if os.environ.get("HERMES_KANBAN_TASK"):
        raise PermissionError("continue-pr is operator-only")
    reason = str(_kb.redact_review_value(reason)).strip()
    if not reason or not actor.strip() or not 0 < run_id < 2**63:
        raise ValueError("actor, reason and a valid run id are required")
    with _kb.write_txn(conn):
        comment = _recent_pr(conn, task_id, int(time.time()))
        owner = _release_owner(conn, task_id, run_id, url, comment)
        if not owner:
            raise ValueError("expected an unclaimed ready task released from this implementation run's dependency")
        if not comment or not _matches_pr(comment, url):
            raise ValueError("URL must match the latest recent PR comment unambiguously")
        if check_respawn_guard(conn, task_id) != "active_pr":
            raise ValueError("task is not held solely by the active PR guard")
        _kb._append_event(conn, task_id, "pr_continuation", {
            "url": url, "comment_id": comment.id, "implementer": owner,
            "actor": actor, "reason": reason[:500],
        }, run_id=run_id)


def _continuation(conn, task_id, comment):
    event = conn.execute(
        "SELECT run_id, payload FROM task_events WHERE task_id = ? AND kind = 'pr_continuation' "
        "ORDER BY id DESC LIMIT 1", (task_id,),
    ).fetchone()
    if not event or not event["run_id"]:
        return None
    data = _kb._json_dict(event["payload"])
    if data.get("comment_id") != comment.id or not _matches_pr(comment, data.get("url")):
        return None
    owner = _release_owner(conn, task_id, event["run_id"], data["url"], comment)
    return data if owner and owner == data.get("implementer") else None


def check_respawn_guard(
    conn: sqlite3.Connection, task_id: str, *, lane: str = "ready", claim_extra: Optional[dict] = None,
    manual: bool = False,
) -> Optional[str]:
    """Return a guard reason if ``task_id`` should NOT be re-spawned, else None.

    Called per ready/review row before any claim attempt. Priority order:
    ``"infrastructure_cooldown"`` (latest run is a ``spawn_failed`` the host
    refused — no restart-safe scope — within the cooldown; never counted),
    ``"rate_limit_cooldown"`` (latest run ``rate_limited`` within the cooldown;
    checked BEFORE ``blocker_auth`` because the run's own recorded error is
    quota-flavored and would otherwise park the task forever — that path never
    increments ``consecutive_failures``), ``"blocker_auth"`` (the evidence
    picked by ``_blocker_evidence`` matches a quota/auth pattern while the
    task's ``last_failure_error`` stamp still stands — ``unblock_task``,
    ``complete_task`` or ``assign_task`` to a different profile NULLs the stamp, and a cleared
    stamp is the operator's "retry"; the breaker still trips eventually), then
    for the ready lane only ``"recent_success"`` (completed run within the window, unless
    a re-queue event arrived after it — a deliberate re-run) and ``"active_pr"``
    (PR URL in a recent comment; re-spawning risks a duplicate PR — unless a
    handoff event followed the comment: the named profile must work on that
    PR, or an operator authorized a single post-dependency continuation).
    The review lane skips the last two: they are the *inputs* to a review
    handoff. Stale / dead claim locks are NOT a guard reason — the reclaim
    passes own those.
    """
    row = conn.execute(
        "SELECT last_failure_error FROM tasks WHERE id = ?",
        (task_id,),
    ).fetchone()
    if row is None:
        return None

    now = int(time.time())
    # Existing direct claims of ordinary cards are not dispatch retries.
    # A card with PR evidence must pass every guard even for manual claims.
    manual_pr = _recent_pr(conn, task_id, now) if manual else None
    if manual and manual_pr is None:
        return None

    # 1. Rate-limit cooldown — see docstring for why this precedes blocker_auth.
    #    LATEST run only: a newer crash/completion supersedes the rate-limit run.
    #    An infrastructure spawn refusal (#114720) shares the cooldown: the host
    #    condition is not the card's (its text may still say 403), so it retries
    #    forever, spaced, and reaches neither the breaker nor blocker_auth.
    rl_cooldown = _kb._resolve_rate_limit_cooldown_seconds()
    latest_run = conn.execute(
        "SELECT outcome, ended_at, metadata, error FROM task_runs "
        "WHERE task_id = ? AND ended_at IS NOT NULL "
        "ORDER BY ended_at DESC, id DESC LIMIT 1",  # runs end on whole seconds: the later insert wins a tie
        (task_id,),
    ).fetchone()
    infrastructure = (latest_run is not None and latest_run["outcome"] == "spawn_failed"
                      and bool(_kb._json_dict(latest_run["metadata"]).get("infrastructure")))
    ended_at = _kb._to_epoch(latest_run["ended_at"]) if infrastructure else None
    if rl_cooldown > 0 and ended_at is not None and (now - ended_at) < rl_cooldown:
        return "infrastructure_cooldown"
    rate_limited = latest_run is not None and latest_run["outcome"] == "rate_limited"
    if rate_limited and rl_cooldown > 0:
        ended_at = _kb._to_epoch(latest_run["ended_at"])
        if ended_at is not None and (now - ended_at) < rl_cooldown:
            return "rate_limit_cooldown"
        # Skip the run's own quota stamp after cooldown, not the independent
        # duplicate-work checks. A rate limit cannot renew a consumed grant.

    # 2. Quota / auth blocker: retrying immediately will not help.  The text
    #    judged is normally the LATEST ended run's own ``error`` (fallbacks in
    #    ``_blocker_evidence``), not the task-level ``last_failure_error``:
    #    that stamp is only written on failures and cleared only on success,
    #    unblock, a manual reclaim, reassignment or a board transfer, so a later run ending ``blocked``/
    #    ``review_requested``/``changes_requested`` leaves a stale quota
    #    string parked over evidence that no longer holds it (#119070).  The
    #    stamp still gates the match (``_blocker_evidence`` returns None while
    #    it is NULL) because NULLing it is the operator's "retry"; without the
    #    gate, a cleared task would re-park on the same run's error with no CLI
    #    escape left.  A plain crash is different: its
    #    persisted error includes the worker's last captured output, which is
    #    context rather than a diagnosis and may contain benign commands such
    #    as ``claude auth status`` (#117097).
    err = None if rate_limited else _blocker_evidence(row["last_failure_error"], latest_run)
    latest_outcome = latest_run["outcome"] if latest_run is not None else None
    if err and latest_outcome != "crashed" and not infrastructure and _RESPAWN_BLOCKER_RE.search(err):
        return "blocker_auth"

    # Review-lane spawns stop here: a recent completed run and a fresh PR URL
    # are the canonical *inputs* to a review handoff, not duplicate-work signals.
    if lane == "review":
        return None

    # 3. Completed run within guard window. Exception: an explicit re-queue
    #    AFTER that success (done→ready drag, re-promotion, unblock, reclaim) is
    #    a deliberate "run it again" — otherwise a manual done→ready would sit
    #    silently held until the window elapses.
    success = max((t for t, _ in _rows_since(
        conn, "task_runs", task_id, now - _RESPAWN_GUARD_SUCCESS_WINDOW, "AND outcome = 'completed'")), default=None)
    if success is not None and not any(_rows_since(
            conn, "task_events", task_id, success, "AND kind IN ('status', 'promoted', 'unblocked', 'reclaimed')")):
        return "recent_success"

    # 4. GitHub PR URL in a recent comment — prior worker already opened a PR.
    #    Exception: a handoff AFTER the newest PR comment (operator reassign,
    #    reviewer changes_requested, review reopen) names the profile that must
    #    now work on THAT PR — a closer or the implementer finishing it, not a
    #    duplicate implementation (#111910). A crash/reclaim is not a handoff,
    #    so the worker that opened the PR is still not re-spawned against it.
    comment = manual_pr if manual else _recent_pr(conn, task_id, now)
    if comment:
        continuation = _continuation(conn, task_id, comment)
        if continuation:
            if claim_extra is not None:
                claim_extra["pr_continuation"] = continuation
            return None
        # Strictly after: a same-second tie stays guarded (fail closed).
        if any(_is_handoff_event(e["kind"], e["payload"]) for _, e in _rows_since(
                conn, "task_events", task_id, comment.guard_time,
                "AND kind IN ('assigned', 'changes_requested', 'review_reopened')", cols=", kind, payload", strict=True)):
            return None
        return "active_pr"

    return None


_GUARD_TIME_COLS = {"task_runs": "ended_at", "task_events": "created_at", "task_comments": "created_at"}

# Failing outcomes whose ``_record_task_failure`` path stamps ``last_failure_error`` together
# with closing the run: when such a run carries no text of its own, the stamp stands in for it.
_STAMPING_OUTCOMES = frozenset({"spawn_failed", "timed_out", "gave_up"})


def _blocker_evidence(stamp: Any, latest_run: Optional[sqlite3.Row]) -> Optional[str]:
    """Text that may still claim a quota/auth blocker, or None.

    None while the stamp is cleared (the operator's retry latch). Otherwise the latest ended run's
    own ``error``; the stamp stands in when there is no ended run at all (boards migrated from
    ``last_spawn_error``) or the latest run is a stamping failure that recorded no text."""
    if stamp is None:
        return None
    if latest_run is None:
        return _kb._lossy_text(stamp)
    if latest_run["error"] is not None:
        return _kb._lossy_text(latest_run["error"])
    return _kb._lossy_text(stamp) if latest_run["outcome"] in _STAMPING_OUTCOMES else None


def _rows_since(conn: sqlite3.Connection, table: str, task_id: str, since: int, where: str = "", *,
                cols: str = "", strict: bool = False, unreadable: Optional[int] = None) -> Iterator[tuple[int, Any]]:
    """``(epoch, row)`` for ``task_id``'s ``table`` rows timed at/after ``since`` (after, if ``strict``).
    SQLite sorts TEXT above every INTEGER, so the indexed range also returns every text stamp (written
    outside the mutators, #97455); those are decided on their parsed epoch. An unreadable time is
    dropped (never guards or lifts) unless the caller substitutes ``unreadable``."""
    col = _GUARD_TIME_COLS[table]
    sql = f"SELECT {col}{cols} FROM {table} WHERE task_id = ? {where} AND {col} {'>' if strict else '>='} ?"
    for row in conn.execute(sql, (task_id, since)):
        t = _kb._to_epoch(row[0])
        t = unreadable if t is None else t
        if t is not None and (t > since if strict else t >= since):
            yield t, row


def _is_handoff_event(kind: str, payload: Optional[str]) -> bool:
    """Only an ``assigned`` event that moves the card to a DIFFERENT profile is
    a handoff. A no-op re-assign (dev→dev via CLI/dashboard/``reassign
    --reclaim``), an unassign, or the dispatcher's own
    ``kanban.default_assignee`` write would otherwise lift ``active_pr`` for
    the very implementer that opened the PR. Events without ``from`` (written
    before it was recorded) are not trusted as handoffs — fail closed."""
    if kind != "assigned":
        return True
    data = _kb._json_or(payload, {})
    if not isinstance(data, dict) or data.get("source") == "kanban.default_assignee":
        return False
    to = data.get("assignee")
    return bool(to) and "from" in data and data["from"] != to


from hermes_cli import kanban_db as _kb
