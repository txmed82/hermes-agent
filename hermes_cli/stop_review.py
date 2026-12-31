"""Single-use acceptance checks for self-owned managed attempts.

A review is deliberately not a dispatchable task: even an empty tool list on
an ordinary worker would give it a provider and an execution environment.
Only the board ledger changes. No task event, subscription or prompt is a grant.
"""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
import os
import re
import sqlite3
from time import time as _now

from agent.delegation_context import is_dispatcher_owned_worker_context
from hermes_cli import handoff, kanban_db as kb, profiles
from persistence.core.errors import STORE_FAILURES, TransientStoreError
from hermes_cli.kanban_db_connect import _main_db_file, write_txn
from hermes_cli.sqlite_safe_read import connect_tracked


_PURPOSE = "compare-run-summary-v1"
_LIFETIME = 86400
_TABLE = """CREATE TABLE IF NOT EXISTS stop_reviews (
    task_id TEXT NOT NULL, run_id INTEGER PRIMARY KEY, board TEXT NOT NULL, owner TEXT NOT NULL,
    purpose TEXT NOT NULL, expected TEXT NOT NULL, expires INTEGER NOT NULL, fingerprint TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'armed', stop_id INTEGER, status TEXT, matched INTEGER,
    prior_match INTEGER, checked_at INTEGER)"""
_COLUMNS = "board, task_id, run_id, purpose, expires, state, stop_id, status, matched, prior_match, checked_at"
_INVALID = (AttributeError, ValueError, KeyError, TypeError, IndexError, OverflowError, OSError, RecursionError)


class _Pending(Exception):
    """Await a durable receipt; never a reason to relaunch."""


def _restricted():
    return (handoff._restricted() or not is_dispatcher_owned_worker_context()
            or any(os.environ.get(key) for key in ("HERMES_KANBAN_BOARD", "HERMES_KANBAN_WORKSPACE"))
            or os.environ.get("HERMES_SESSION_SOURCE") in {"cron", "kanban"})


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _file_id(path):
    stat = path.stat()
    return str(path), stat.st_dev, stat.st_ino


def _marker(conn, tid, rid, kind):
    rows = conn.execute("SELECT id, payload FROM task_events WHERE task_id=? AND run_id=? AND kind=? LIMIT 2",
                        (tid, rid, kind)).fetchall()
    if len(rows) != 1:
        raise ValueError("missing or ambiguous managed worker")
    return rows[0][0], kb._json_dict(rows[0][1])


def _owner(origin, store, receipt, active):
    from persistence_assembly import open_persistence_reader
    try:
        with open_persistence_reader(store, patience_s=0.05) as reader:
            rows = reader.admissions.match(session_id=receipt["session_id"], request_id=receipt["request_id"])
            if not reader.sessions.get(origin) or len(rows) != 1 or (active and rows[0].status != "started"):
                raise ValueError("expected this origin and a unique managed admission")
            if not active:
                if rows[0].status != "terminal":
                    raise _Pending
                if rows[0].outcome != "completed":
                    raise ValueError("owner interrupted")
    except TransientStoreError as exc:
        raise _Pending from exc
    except STORE_FAILURES as exc:
        raise ValueError("owner proof unavailable") from exc


def _snapshot(conn, grant):
    tid, rid, owner = grant["task_id"], grant["run_id"], grant["owner"]
    path = handoff._board(grant["board"])
    if (_main_db_file(conn) != str(path) or grant["purpose"] != _PURPOSE
            or not re.fullmatch("[a-f0-9]{64}", grant["expected"])):
        raise ValueError("wrong board or purpose")
    task, run = handoff._attempt(conn, tid, rid, owner)
    claim, _ = _marker(conn, tid, rid, "claimed")
    admission, receipt = _marker(conn, tid, rid, "owner_admitted")
    bound, worker = _marker(conn, tid, rid, "worker_bound")
    store = profiles.get_profile_dir(owner).resolve(strict=True) / "state.db"
    request = "kanban:" + json.dumps([grant["board"], tid, rid], separators=(",", ":"))
    if (not claim < admission < bound or receipt.get("db") != str(store) or store.is_symlink()
            or not store.is_file() or receipt.get("request_id") != request or not receipt.get("session_id")
            or worker.get("claim_lock") != run["claim_lock"] or not task["session_id"]
            or task["objective_version"] is not None or not run["claim_lock"].startswith(kb._host_prefix())):
        raise ValueError("expected a local managed attempt")

    # Exclude only lifecycle fields changed by heartbeats or normal settlement.
    changing = {"status", "result", "completed_at", "current_run_id", "claim_lock", "claim_expires",
                "worker_pid", "worker_started_at", "last_heartbeat_at", "block_kind", "block_recurrences",
                "consecutive_failures", "last_failure_error"}
    identity = {key: task[key] for key in task.keys() if key not in changing}
    binding = [grant["purpose"], grant["board"], grant["expected"], grant["expires"], _file_id(path),
               _file_id(store), identity, kb.parent_ids(conn, tid), rid, run["started_at"], run["claim_lock"],
               run["max_runtime_seconds"], claim, admission, receipt, bound, worker]
    return task, run, worker, bound, _sha(json.dumps(binding, sort_keys=True)), store, receipt


def _check_runtime(run, end):
    if end < run["started_at"] or (run["max_runtime_seconds"] and end - run["started_at"] >= run["max_runtime_seconds"]):
        raise ValueError("outside attempt window")


def _arm(conn, args, owner):
    if args.verify_only is not True or not re.fullmatch("[a-f0-9]{64}", args.expected_sha256 or ""):
        raise ValueError("arm requires --verify-only and --expected-sha256")
    grant: dict = dict(board=args.board, task_id=args.task_id, run_id=args.run_id, owner=owner,
                 purpose=_PURPOSE, expected=args.expected_sha256, expires=int(_now()) + _LIFETIME)
    task, run, worker, _, digest, store, receipt = _snapshot(conn, grant)
    from hermes_cli.kanban_db_dispatch import _process_fingerprint
    if (task["tenant"] != args.tenant or _sha(task["session_id"]) != args.origin_sha256
            or task["status"] != "running" or task["current_run_id"] != args.run_id
            or task["claim_lock"] != run["claim_lock"] or run["status"] != "running" or run["ended_at"]
            or run["claim_expires"] != task["claim_expires"]):
        raise ValueError("expected a live attempt for this origin and tenant")
    try:
        _owner(task["session_id"], store, receipt, True)
    except _Pending as exc:
        raise ValueError("owner busy") from exc
    conn.execute(_TABLE)
    if not worker["started_at"] or _process_fingerprint(worker["pid"]) != worker["started_at"]:
        raise ValueError("worker no longer bound")
    now = _now()
    _check_runtime(run, now)
    if min(task["claim_expires"], grant["expires"]) <= now:
        raise ValueError("expired attempt")
    conn.execute("INSERT INTO stop_reviews(task_id,run_id,board,owner,purpose,expected,expires,fingerprint) "
                 "VALUES (:task_id,:run_id,:board,:owner,:purpose,:expected,:expires,:fingerprint)",
                 dict(grant, fingerprint=digest))


def command(args):
    owner = profiles.current_profile_name()
    if (_restricted() or os.environ.get("HERMES_TENANT") or os.environ.get("HERMES_SESSION_ID")
            or not owner or not profiles.profile_matches_home(owner) or not profiles.profile_exists(owner)):
        raise PermissionError("stop-review requires the unpinned owner operator")
    path = handoff._board(args.board)
    key = (args.task_id, args.run_id, args.board, owner)
    where = " WHERE task_id=? AND run_id=? AND board=? AND owner=?"
    try:
        with closing(connect_tracked(path.as_uri() + "?mode=rw", uri=True, isolation_level=None)) as conn:
            conn.row_factory = sqlite3.Row
            with write_txn(conn):
                if args.operation == "arm":
                    _arm(conn, args, owner)
                elif args.operation == "cancel":
                    cancel = "UPDATE stop_reviews SET state='cancelled'" + where + " AND state='armed' AND expires>?"
                    if not conn.execute(cancel, (*key, _now())).rowcount:
                        raise ValueError("no pending review")
                elif args.operation != "status":
                    raise ValueError("unknown operation")
                conn.execute("UPDATE stop_reviews SET state='expired'" + where + " AND state='armed' AND expires<=?",
                             (*key, _now()))
                row = conn.execute("SELECT " + _COLUMNS + " FROM stop_reviews" + where, key).fetchone()
                if not row:
                    raise ValueError("no matching review")
                return json.dumps(dict(row))
    except (sqlite3.Error, OverflowError, KeyError, TypeError, AttributeError, IndexError, RecursionError) as exc:
        raise ValueError("review unavailable; check registration and exact attempt") from exc


def _installed(conn):
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='stop_reviews'").fetchone()


def capture(conn, tid, rid, row, *, force=False):
    """In the worker's close transaction only. An operator stop has no capture.

    Never make a lifecycle write depend on the optional ledger. Missing
    provenance cannot be reconstructed by replaying the stop event later.
    """
    try:
        if rid is None or force or os.environ.get("HERMES_KANBAN_TASK") != tid:
            return
        if _installed(conn) and conn.execute(
                "SELECT 1 FROM stop_reviews WHERE run_id=? AND task_id=? AND state='armed'", (rid, tid)).fetchone():
            _, worker = _marker(conn, tid, rid, "worker_bound")
            from hermes_cli.kanban_db_dispatch import _process_fingerprint
            if (row["claim_expires"] == row["lease"] and row["lease"] > _now()
                    and row["claim_lock"] == worker["claim_lock"]
                    and worker["pid"] == os.getpid() and worker["started_at"]
                    and worker["started_at"] == _process_fingerprint(os.getpid())):
                conn.execute("UPDATE stop_reviews SET stop_id=last_insert_rowid() "
                             "WHERE task_id=? AND run_id=? AND state='armed' AND stop_id IS NULL "
                             "AND expires>?", (tid, rid, _now()))
    except (sqlite3.Error, RuntimeError, *_INVALID):
        kb._log.warning("Could not bind optional stop review")


@dataclass(frozen=True)
class Evidence:
    stop_id: int
    status: str
    summary_digest: str
    prior_digest: str | None


def _check_events(conn, run, worker, bound, stop, event):
    tid, rid = run["task_id"], run["id"]
    # Allow ordinary liveness records and identical redeliveries, not
    # intervening holds or assignments (even if subsequently restored).
    for row in conn.execute("SELECT id, run_id, kind, payload FROM task_events WHERE task_id=? AND id>? "
                            "AND NOT (run_id IS ? AND ((id<? AND kind='heartbeat') OR "
                            "(id>=? AND kind=? AND payload IS ?) OR (id>? AND kind='worker_result')))",
                            (tid, bound, rid, stop, stop, *event, stop)):
        data = kb._json_dict(row["payload"])
        if row["run_id"] != rid:
            raise ValueError("another intervention")
        if row["id"] > stop:
            if (row["kind"] != "spawned" or run["worker_pid"] is not None
                    or data.get("claim_lock") != run["claim_lock"] or type(data.get("pid")) is not int
                    or data["pid"] <= 0):
                raise ValueError("intervention after stop")
            if kb._pid_alive(data["pid"]):
                raise _Pending
            continue
        if row["kind"] == "claim_extended" and data.get("claim_lock") == run["claim_lock"] and (
                data.get("reason") == "pid_alive" and data.get("worker_pid") == run["worker_pid"]):
            continue
        if row["kind"] == "spawned" and (data.get("pid"), data.get("started_at")) == (
                run["worker_pid"], run["worker_started_at"]):
            continue
        raise ValueError("another intervention")
    results = conn.execute("SELECT DISTINCT payload FROM task_events WHERE task_id=? AND run_id=? "
                           "AND kind='worker_result' LIMIT 2", (tid, rid)).fetchall()
    if len(results) > 1:
        raise ValueError("conflicting exit receipts")
    if not results:
        raise _Pending
    result = kb._json_dict(results[0][0])
    code = result.get("exit_code")
    if (type(code) is not int or code != 0 or result.get("pid") != worker["pid"]
            or result.get("claim_lock") != run["claim_lock"]):
        raise ValueError("not a clean exit")


def _evidence(conn, grant):
    task, run, worker, bound, digest, _, _ = _snapshot(conn, grant)
    if digest != grant["fingerprint"]:
        raise ValueError("scope changed")
    tid, rid, stop = task["id"], run["id"], grant["stop_id"]
    if not stop or stop <= bound or run["error"]:
        raise ValueError("not a managed stop")
    _check_runtime(run, run["ended_at"])
    event = conn.execute("SELECT kind, payload FROM task_events WHERE task_id=? AND run_id=? AND id=?",
                         (tid, rid, stop)).fetchone()
    if not event:
        raise ValueError("stop evidence no longer retained")
    status = {"completed": "done", "blocked": "blocked", "block_loop_detected": "triage"}[event[0]]
    if task["status"] != status or not run["summary"] or len(run["summary"]) > 16384:
        raise ValueError("missing or oversized evidence")
    if status == "done":
        handoff._closed(task, run, "done", "completed")
    else:
        # The recurrence breaker closes the run as blocked but parks the task in triage.
        data = kb._json_dict(event[1])
        if (data.get("requested_kind") == "dependency" or task["block_kind"] != data["kind"]
                or task["block_recurrences"] != data["recurrences"]
                or run["summary"] != data["reason"]):
            raise ValueError("changed hold")
        handoff._closed(dict(task, status="blocked"), run, "blocked", "blocked")
    _check_events(conn, run, worker, bound, stop, event)
    for pid in (worker["pid"], run["worker_pid"]):
        if pid and kb._pid_alive(pid):
            raise _Pending
    prior = None
    if status == "triage":
        previous = conn.execute("SELECT summary, profile FROM task_runs WHERE task_id=? AND id<? AND outcome='blocked' "
                                "ORDER BY id DESC LIMIT 1", (tid, rid)).fetchone()
        if previous and previous[1] == grant["owner"] and previous[0] and len(previous[0]) <= 16384:
            prior = _sha(previous[0])
    return Evidence(stop, status, _sha(run["summary"]), prior)


def _verify(pointer: Evidence, expected: str):
    """Pure comparison. No board, content, file path, tools or provider."""
    prior = pointer.prior_digest
    return pointer.summary_digest == expected, None if prior is None else pointer.summary_digest == prior


def _owner_ready(conn, grant):
    # Read the immutable terminal admission outside the board write lock. The
    # fingerprint covers the store inode, exact receipt and attempt; recheck
    # it in the transaction before using the result.
    try:
        task, _, _, _, digest, store, receipt = _snapshot(conn, grant)
        if digest != grant["fingerprint"]:
            return False
        _owner(task["session_id"], store, receipt, False)
        return True
    except _INVALID:
        return False


def _consume(conn, grant, ready) -> bool:
    """Transition the grant; True when its state changed, False while still pending."""
    rid = grant["run_id"]
    try:
        remaining = grant["expires"] - _now()
        if remaining <= 0:
            conn.execute("UPDATE stop_reviews SET state='expired' WHERE run_id=? AND state='armed'", (rid,))
            return True
        if remaining > _LIFETIME:
            # A deadline beyond the armed lifetime can only come from a backward clock jump or an
            # altered row: the grant is unusable, not merely timed out.
            conn.execute("UPDATE stop_reviews SET state='invalid' WHERE run_id=? AND state='armed'", (rid,))
            return True
        if not ready:
            raise ValueError("invalid owner")
        pointer = _evidence(conn, grant)
        matched, prior = _verify(pointer, grant["expected"])
    except _Pending:
        return False
    except _INVALID:
        conn.execute("UPDATE stop_reviews SET state='invalid' WHERE run_id=? AND state='armed'", (rid,))
        return True
    now = _now()
    conn.execute("UPDATE stop_reviews SET state='verified', status=?, matched=?, prior_match=?, checked_at=? "
                 "WHERE run_id=? AND state='armed' AND stop_id=? AND expires>?",
                 (pointer.status, matched, prior, int(now), rid, pointer.stop_id, now))
    return True


def reconcile(conn, board, profile_filter, cap, running):
    """The same transaction both evaluates and consumes. No acknowledgement gap."""
    try:
        if not board or _restricted() or not _installed(conn):
            return
        if str(handoff._board(board)) != _main_db_file(conn):
            return
        allowed = profile_filter()
        if allowed is None:
            return
        # Foreign rows (owners this home does not serve) stay armed for the home that serves them,
        # but they are not fetched here: pick the owners among the armed set once, then filter in SQL
        # and back it with an index so a shared board's foreign history costs no per-tick scan.
        owners = [row[0] for row in conn.execute(
            "SELECT DISTINCT owner FROM stop_reviews WHERE board=? AND state='armed'", (board,)).fetchall()]
        allowed_owners = [name for name in owners if allowed(name)]
        if not allowed_owners:
            return
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='index' AND name='stop_reviews_armed_owner'").fetchone():
            with write_txn(conn):
                conn.execute("CREATE INDEX IF NOT EXISTS stop_reviews_armed_owner "
                             "ON stop_reviews(board, state, owner, expires)")
        marks = ",".join("?" * len(allowed_owners))
        pending = (" FROM stop_reviews WHERE board=? AND state='armed' AND owner IN (" + marks + ") "
                   "AND (expires<=? OR NOT EXISTS (SELECT 1 FROM tasks WHERE id=task_id AND current_run_id=run_id "
                   "AND status='running'))")
        budget = 4
        for grant in conn.execute("SELECT *" + pending + " ORDER BY expires, run_id",
                                  (board, *allowed_owners, _now())).fetchall():
            owner = grant["owner"]
            if cap and running.get(owner, 0) >= cap:
                continue  # deferred by the cap: not a failed candidate
            try:
                ready = grant["expires"] > _now() and grant["stop_id"] and _owner_ready(conn, grant)
            except _Pending:
                continue  # owner admission not terminal: does not consume a window slot
            consumed = False
            with write_txn(conn):
                # A claim can land during the owner read, after the tick snapshot.
                if cap and conn.execute("SELECT COUNT(*) FROM tasks WHERE status='running' AND assignee=?",
                                        (owner,)).fetchone()[0] >= cap:
                    continue
                current = conn.execute("SELECT *" + pending + " AND run_id=?",
                                       (board, *allowed_owners, _now(), grant["run_id"])).fetchone()
                if current == grant:
                    consumed = _consume(conn, grant, ready)
            if consumed:
                budget -= 1
                if budget == 0:
                    break
    except (sqlite3.Error, RuntimeError, *_INVALID):
        kb._log.warning("Stop review unavailable; no worker fallback")