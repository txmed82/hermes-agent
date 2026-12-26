"""One-shot Kanban verification checkpoints. Only the consumer DB is writable."""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import time
from contextlib import closing, ExitStack

from agent.delegation_context import explicit_board_intent_is_pinned
from hermes_cli import kanban_db as kb
from hermes_cli.kanban_db_connect import _main_db_file, write_txn
from hermes_cli.kanban_db_respawn_guard import check_respawn_guard
from hermes_cli.kanban_pr_acceptance import _PR
from hermes_cli.profiles import current_profile_name
from hermes_cli.sqlite_safe_read import connect_tracked


# Not part of task export/import. A copied event or comment is never a grant.
_TABLE = """CREATE TABLE IF NOT EXISTS verification_waits (
    checkpoint INTEGER PRIMARY KEY, id TEXT NOT NULL, assignee TEXT NOT NULL,
    run_id INTEGER NOT NULL, board TEXT NOT NULL, producer_board TEXT NOT NULL,
    producer TEXT NOT NULL, producer_run INTEGER NOT NULL, fingerprint TEXT NOT NULL,
    contract TEXT NOT NULL, expires INTEGER NOT NULL, UNIQUE(id, run_id))"""


def _restricted():
    return explicit_board_intent_is_pinned() or any(os.environ.get(k) for k in (
        "HERMES_KANBAN_DB", "HERMES_KANBAN_CLAIM_LOCK", "HERMES_KANBAN_RUN_ID"))


def _board(slug):
    if kb._require_slug(slug) != slug:
        raise ValueError("use exact board slugs")
    root = kb.kanban_home().resolve(strict=True)
    directory = root / "kanban" / "boards" / slug
    marker = directory / "board.json"
    if slug != kb.DEFAULT_BOARD or marker.exists():
        if marker.resolve(strict=True) != marker or not marker.is_file():
            raise ValueError("invalid board marker")
        meta = kb._json_dict(marker.read_text(encoding="utf-8-sig"))
        if not meta or meta.get("archived") or meta.get("slug", slug) != slug:
            raise ValueError("inactive board")
    path = (root if slug == kb.DEFAULT_BOARD else directory) / "kanban.db"
    if path.resolve(strict=True) != path or not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError("expected distinct canonical board file")
    return path


def _attempt(conn, tid, rid, owner):
    if not re.fullmatch(r"t_[0-9a-f]{8}", tid) or not 0 < rid < 2**63:
        raise ValueError("invalid attempt")
    task = conn.execute("SELECT * FROM tasks WHERE id=?", (tid,)).fetchone()
    run = conn.execute("SELECT * FROM task_runs WHERE task_id=? ORDER BY id DESC LIMIT 1", (tid,)).fetchone()
    if (not owner or not task or task["assignee"] != owner or task["created_by"] != owner
            or not run or run["id"] != rid or run["profile"] != owner or not run["claim_lock"]):
        raise ValueError("expected latest same-owner attempt")
    created = kb._json_dict(kb._row_get(kb._latest_event(conn, tid, "created"), "payload"))
    claim = kb._json_dict(kb._row_get(kb._latest_event(conn, tid, "claimed", rid), "payload"))
    if (created.get("assignee") != owner or created.get("creator_task_id") is not None
            or created.get("tenant") != task["tenant"] or claim.get("lock") != run["claim_lock"]
            or claim.get("run_id") != rid or claim.get("source_status", "ready") != "ready"
            or kb._latest_event(conn, tid, "imported") or not kb._parents_satisfied(conn, tid)
            or conn.execute("SELECT 1 FROM task_runs WHERE task_id=? AND id<>? AND ended_at IS NULL",
                            (tid, rid)).fetchone()):
        raise ValueError("invalid provenance or local dependencies")
    return task, run


def _closed(task, run, status, outcome):
    if (task["status"] != status or run["status"] != status or run["outcome"] != outcome
            or not run["ended_at"] or any(task[key] is not None for key in
                                         ("current_run_id", "claim_lock", "claim_expires", "worker_pid"))):
        raise ValueError("expected closed attempt")


def _checkpoint(conn, grant):
    from hermes_cli import objective_returns
    tid, rid = grant["id"], grant["run_id"]
    task, run = _attempt(conn, tid, rid, grant["assignee"])
    condition = None
    if "objective_version" in task.keys() and task["objective_version"] is not None:
        if "contract" not in grant.keys() or not str(grant["contract"]).startswith(objective_returns.PREFIX):
            raise ValueError("objective requires an evidence-bound return, not a legacy handoff")
        condition = objective_returns.checkpoint(conn, grant, run)
    elif "contract" in grant.keys() and str(grant["contract"]).startswith(objective_returns.PREFIX):
        raise ValueError("missing objective")
    _closed(task, run, "blocked", "blocked")
    if run["worker_pid"] and (not run["claim_lock"].startswith(kb._host_prefix())
                              or kb._worker_alive(run["worker_pid"], run["worker_started_at"])):
        raise ValueError("previous worker still active")
    # Notes and dispatcher diagnostics do not alter authority. Edits do:
    # never run changed instructions on a grant for the old task body.
    event = conn.execute(
        "SELECT id, kind, run_id, payload FROM task_events WHERE task_id=? "
        "AND kind NOT IN ('terminal_worker_reaped','handoff_waiting','skipped_nonspawnable',"
        "'respawn_guarded','commented') AND (?=0 OR kind NOT IN ('worker_result','spawned')) "
        "ORDER BY id DESC LIMIT 1", (tid, int(bool(condition))),
    ).fetchone()
    if not event or (event["id"], event["kind"], event["run_id"]) != (grant["checkpoint"], "blocked", rid):
        raise ValueError("stale checkpoint")
    data = kb._json_dict(event["payload"])
    if condition:
        if (task["block_kind"] != "dependency" or data.get("kind") != "dependency"
                or data.get("source_status") != "ready" or data.get("checkpoint_run") != rid
                or type(data.get("objective_return")) is not int):
            raise ValueError("not a cross-board checkpoint")
    elif (task["block_kind"] != "needs_input" or data.get("kind") != "needs_input"
            or data.get("requested_kind") != "dependency" or data.get("rekind_reason") != "no_open_parent"
            or data.get("source_status") != "ready" or data.get("checkpoint_run") != rid
            or task["block_recurrences"] != 1 or task["goal_mode"] and task["goal_max_turns"] is not None
            and task["goal_max_turns"] < 1):
        raise ValueError("expected run-bound dependency-only checkpoint")
    return task, condition


def _receipt(conn, grant, task, run):
    tid, rid = grant["producer"], grant["producer_run"]
    if task["status"] == "running":
        if (task["current_run_id"] != rid or run["status"] != "running" or run["ended_at"] is not None
                or task["claim_lock"] != run["claim_lock"] or run["outcome"] is not None
                or (task["claim_expires"] or 0) <= time.time()):
            raise ValueError("producer claim changed or expired")
        return None
    _closed(task, run, "done", "completed")
    terminal = conn.execute(
        "SELECT kind, run_id FROM task_events WHERE task_id=? AND kind IN "
        "('completed','status','assigned','archived','unblocked','claimed','reclaimed',"
        "'blocked','review_requested','review_reopened','descendant_invalidated') ORDER BY id DESC LIMIT 1",
        (tid,),
    ).fetchone()
    if not terminal or tuple(terminal) != ("completed", rid):
        raise ValueError("missing completion")
    result = {"board": grant["producer_board"], "task": tid, "run": rid}
    contract = task["completion_contract"] or "local-only"
    if contract != "local-only":
        event = kb._latest_event(conn, tid, "pr_acceptance", rid)
        data = kb._json_dict(kb._row_get(event, "payload"))
        if (not _PR.fullmatch(contract) or data.get("ok") is not True or data.get("pr_url") != contract
                or data.get("classification") != "success" or not re.fullmatch("[a-f0-9]{40}", data.get("head_sha") or "")):
            raise ValueError("missing accepted contract")
        result.update(pr=contract, head=data["head_sha"])
    return result


def _snapshot(conn, grant, fence=None):
    if _restricted():
        raise PermissionError("a pinned worker cannot inspect a producer")
    target = _board(grant["board"])
    if str(target) != _main_db_file(conn) or grant["producer_board"] == grant["board"]:
        raise ValueError("board mismatch")
    consumer, condition = _checkpoint(conn, grant)
    source = _board(grant["producer_board"])
    # Never init/migrate/repair a producer or take a second writer lock.
    reader = fence.open(source) if fence else closing(connect_tracked(source.as_uri() + "?mode=ro", uri=True, timeout=0.2))
    with reader as other:
        other.row_factory = sqlite3.Row
        other.execute("BEGIN")
        producer, run = _attempt(other, grant["producer"], grant["producer_run"], grant["assignee"])
        if (producer["tenant"], producer["session_id"]) != (consumer["tenant"], consumer["session_id"]):
            raise ValueError("origin or tenant mismatch")
        receipt = _receipt(other, grant, producer, run)
        contract = producer["completion_contract"] or "local-only"
        if condition:
            from hermes_cli import objective_returns
            if contract != "local-only":
                raise ValueError("unsupported producer contract")
            if receipt:
                receipt = objective_returns.verify(other, grant, condition, run, receipt, fence)
                stop = conn.execute("SELECT created_at FROM task_events WHERE id=?", (grant["checkpoint"],)).fetchone()
                receipt["eligible_at"] = max(stop[0], receipt["completed_at"])
            return grant["fingerprint"], grant["contract"], receipt
        identity = [tuple(consumer), run["claim_lock"], run["started_at"], producer["created_at"],
                    producer["title"], producer["body"], kb.parent_ids(conn, consumer["id"])]
        for path in (target, source):
            stat = path.stat()
            identity.extend((stat.st_dev, stat.st_ino))
        digest = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
        return digest, contract, receipt


def _cancel(args):
    path = _board(args.board)
    with closing(connect_tracked(path.as_uri() + "?mode=rw", uri=True, isolation_level=None)) as conn:
        conn.row_factory = sqlite3.Row
        with write_txn(conn):
            row = conn.execute("SELECT * FROM verification_waits WHERE id=? AND run_id=? "
                               "AND assignee=? AND board=?", (args.task_id, args.run_id,
                                                            current_profile_name(), args.board)).fetchone()
            if not row or not _consume(conn, row, "handoff_cancelled"):
                raise ValueError("no matching pending handoff")
    return "Verification cancelled; task state unchanged."


def register(conn, grant):
    conn.execute(_TABLE)
    conn.execute("INSERT INTO verification_waits VALUES "
                 "(:checkpoint,:id,:assignee,:run_id,:board,:producer_board,:producer,:producer_run,"
                 ":fingerprint,:contract,:expires)", grant)
    payload = {k: v for k, v in grant.items() if k not in {"fingerprint", "contract"}}
    kb._append_event(conn, grant["id"], "handoff_waiting", payload, run_id=grant["run_id"])


def command(args):
    if _restricted():
        raise PermissionError("handoff is operator-only")
    if getattr(args, "kanban_action", None) == "cancel-handoff":
        try:
            return _cancel(args)
        except (sqlite3.Error, OverflowError) as exc:
            raise ValueError("no matching pending handoff") from exc
    if args.verify_only is not True:
        raise PermissionError("handoff requires an unpinned operator and --verify-only")
    grant = dict(id=args.task_id, board=args.board, run_id=args.run_id, checkpoint=args.blocked_event,
                 assignee=current_profile_name(), producer_board=args.from_board, producer=args.producer,
                 producer_run=args.producer_run, expires=int(time.time()) + 7 * 86400)
    try:
        path = _board(args.board)
        with closing(connect_tracked(path.as_uri() + "?mode=rw", uri=True, isolation_level=None)) as conn:
            conn.row_factory = sqlite3.Row
            with write_txn(conn):
                digest, contract, _ = _snapshot(conn, grant)
                register(conn, dict(grant, fingerprint=digest, contract=contract))
    except (sqlite3.Error, OSError, OverflowError, IndexError, TypeError) as exc:
        raise ValueError("handoff unavailable; check board identity and prior registration") from exc
    return "Verification registered; consumer remains blocked until dispatch checks the prerequisite."


def _eligible(conn, grant, board, fence=None):
    if board != grant["board"] or grant["expires"] <= time.time():
        raise ValueError("wrong board or expired")
    from hermes_cli import objective_returns
    try:
        digest, contract, receipt = _snapshot(conn, grant, fence)
    except objective_returns.Pending:
        return None
    except sqlite3.OperationalError as exc:
        if getattr(exc, "sqlite_errorcode", 0) & 255 in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}:
            return None
        raise
    match = _PR.fullmatch(contract)
    if digest != grant["fingerprint"] or grant["contract"] not in {contract, match[1] if match else None}:
        raise ValueError("binding changed")
    guard = receipt and check_respawn_guard(conn, grant["id"])
    if guard in {"infrastructure_cooldown", "rate_limit_cooldown", "recent_success"}:
        return None
    if guard:
        raise ValueError("resume guarded")
    return receipt


def _consume(conn, row, kind, reason=None):
    if conn.execute("DELETE FROM verification_waits WHERE checkpoint=? AND fingerprint=?",
                    (row["checkpoint"], row["fingerprint"])).rowcount:
        payload = {"checkpoint": row["checkpoint"]}
        if reason:
            payload["reason"] = reason
        kb._append_event(conn, row["id"], kind, payload, run_id=row["run_id"])
        return True
    return False


def _unresolved(conn, row, exc):
    # Do not copy paths, exception details or producer data into consumer history.
    reason = "checkpoint_or_producer_changed" if isinstance(exc, ValueError) else "verification_unavailable"
    _consume(conn, row, "handoff_unresolved", reason)


def candidates(conn, board):
    if _restricted() or not conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='verification_waits'").fetchone():
        return []
    ready = []
    for row in conn.execute("SELECT * FROM verification_waits WHERE board=? ORDER BY checkpoint",
                            (board or kb.get_current_board(),)).fetchall():
        try:
            # A return is just a candidate until the native profile and lane caps admit it.
            from hermes_cli import objective_returns
            if str(row["contract"]).startswith(objective_returns.PREFIX) or _eligible(conn, row, board or kb.get_current_board()):
                ready.append(row)
        except (OSError, ValueError, TypeError, sqlite3.Error, LookupError, OverflowError, RecursionError) as exc:
            with write_txn(conn):
                _unresolved(conn, row, exc)
    return ready


def claim(conn, row, board, ttl_seconds):
    if _restricted() or (board or kb.get_current_board()) != row["board"]:
        return None
    from hermes_cli import objective_returns
    if not str(row["contract"]).startswith(objective_returns.PREFIX):
        return _claim(conn, row, board, ttl_seconds)
    try:
        with ExitStack() as stack:
            fence = objective_returns.ProofFence(stack)
            receipt = _eligible(conn, row, row["board"], fence)
            if receipt:
                return _claim(conn, row, board, ttl_seconds, receipt, fence)
    except objective_returns.Pending:
        return None
    except (OSError, ValueError, TypeError, sqlite3.Error, LookupError, OverflowError, RecursionError, AttributeError) as exc:
        with write_txn(conn):
            _unresolved(conn, row, exc)
    return None


def _claim(conn, row, board, ttl_seconds, receipt=None, fence=None):
    with write_txn(conn):
        grant = conn.execute("SELECT * FROM verification_waits WHERE checkpoint=?", (row["checkpoint"],)).fetchone()
        if not grant or tuple(grant) != tuple(row):
            return None
        try:
            if fence:
                _, condition = _checkpoint(conn, grant)
                if not condition or check_respawn_guard(conn, grant["id"]):
                    return None
            else:
                receipt = _eligible(conn, grant, board or kb.get_current_board())
        except (OSError, ValueError, TypeError, sqlite3.Error, LookupError, OverflowError, RecursionError) as exc:
            _unresolved(conn, grant, exc)
            return None
        if not receipt:
            return None
        now = int(time.time())
        tid = grant["id"]
        source = "blocked"
        if "attempt_sha256" in receipt:
            from hermes_cli import objectives
            state = objectives.status(conn, tid)
            if not state or not objectives._allowance(state):
                _unresolved(conn, grant, ValueError("exhausted"))
                return None
            # Never publish an intermediate ready state or grant operator resume authority.
            objectives._save(conn, state, wait=None, run_id=None)
            conn.execute("UPDATE tasks SET status='ready' WHERE id=?", (tid,))
            source = "ready"
        _consume(conn, grant, "unblocked")
        rid = kb._claim_and_open_run(conn, tid, source, kb._claimer_id(),
                                    now + kb._resolve_claim_ttl_seconds(ttl_seconds), now,
                                    expect_assignee=grant["assignee"])
        if rid is None:
            raise RuntimeError("handoff claim lost")
        kb._append_event(conn, tid, "handoff_activated", receipt, run_id=rid)
        task = kb.get_task(conn, tid)
        if fence:
            fence.check()
    if fence:
        from hermes_cli import objective_returns
        try:
            # Catch producer commits or evidence changes during our own COMMIT.
            # Never dispatch, refund or replay a now-ambiguous continuation.
            fence.check()
        except (objective_returns.Pending, OSError, sqlite3.Error):
            kb.block_task(conn, tid, kind="needs_input", expected_run_id=rid,
                          reason="objective: prerequisite changed during activation")
            return None
    kb._fire_task_hook("kanban_task_claimed", task, tid, rid)
    return task


def verification_notice(conn, task):
    # A failed spawn or reclaimed run must not turn a verification into an
    # ordinary retry. Stop carrying the notice at the next lifecycle handoff.
    event = conn.execute(
        "SELECT kind, payload, run_id FROM task_events WHERE task_id=? AND kind IN "
        "('handoff_activated','blocked','dependency_wait','status','completed','assigned',"
        "'imported','review_requested','changes_requested','scheduled','unblocked','archived') "
        "ORDER BY id DESC LIMIT 1", (task.id,),
    ).fetchone()
    if not event or event["kind"] != "handoff_activated":
        return []
    if not conn.execute("SELECT 1 FROM task_runs WHERE id=? AND task_id=? AND profile=?",
                        (event["run_id"], task.id, task.assignee)).fetchone():
        return []
    return ["Verify before proceeding. This prerequisite receipt is a checkpoint only, not approval. "
            "Independently verify current completion, deliverables, release gates and authorizations "
            "before work, compute or spending. If unverifiable, block. Receipt: " + event["payload"], ""]
