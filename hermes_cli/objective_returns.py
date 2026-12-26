"""One-shot, local-only returns. No producer access in the worker that parks."""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import sqlite3
import re
import time

from agent.governed_turn import GovernedTurn, governed_turn_scope
from hermes_cli import handoff, kanban_db as kb, kanban_owner_recovery as owner, objectives


PREFIX = "objective-v1:"


class EvidenceTurn(GovernedTurn):
    """Board-only proof tools. No filesystem artifact delivery or child handoffs."""


class Pending(Exception):
    """Retain the grant and its original deadline; never manufacture a second launch."""


def validate(condition, contract, assignee):
    if handoff._restricted() or handoff.current_profile_name() != assignee or contract != "local-only":
        raise ValueError("objective: returns require the unpinned owner and local-only contract")
    if condition == {"kind": "interrupted_read_only"}:
        return
    if (not isinstance(condition, dict) or set(condition) != {
            "kind", "board", "task", "run", "attempt_sha256", "endpoint"}
            or condition["kind"] != "verified_producer"
            or condition["endpoint"] not in ("positive", "negative")
            or type(condition["run"]) is not int or not 0 < condition["run"] < 2**63
            or any(not isinstance(condition[k], str) for k in ("board", "task", "attempt_sha256"))
            or kb._require_slug(condition["board"]) != condition["board"]
            or not re.fullmatch("t_[0-9a-f]{8}", condition["task"])
            or not re.fullmatch("[a-f0-9]{64}", condition["attempt_sha256"])):
        raise ValueError("objective: invalid return condition")


def attempt_digest(conn, state):
    if state["run_id"] is None:
        return None
    claim = conn.execute("SELECT id,payload,created_at FROM task_events WHERE task_id=? AND run_id=? "
                         "AND kind='claimed' ORDER BY id DESC LIMIT 1", (state["task_id"], state["run_id"])).fetchone()
    if claim:
        return objectives._hash([state["contract"], state["run_id"], tuple(claim)])
    return None


def audit(conn, task, state):
    now = int(time.time())
    events = conn.execute("SELECT kind,payload,created_at FROM task_events WHERE task_id=? AND kind IN "
                          "('handoff_activated','handoff_unresolved','handoff_cancelled','handoff_waiting',"
                          "'objective_resumed') ORDER BY id DESC", (task.id,)).fetchall()
    event = events[0] if events else None
    receipt = kb._json_dict(event["payload"]) if event else {}
    eligible = receipt.get("eligible_at", now)
    end = event["created_at"] if event and event["kind"] in {"handoff_activated", "objective_resumed"} else now
    last = conn.execute("SELECT MAX(created_at) FROM task_events WHERE task_id=? AND kind='objective_state' "
                        "AND json_extract(payload,'$.verified') != '{}' AND id IN "
                        "(SELECT MIN(id) FROM task_events WHERE task_id=? AND kind='objective_state' "
                        "GROUP BY json_extract(payload,'$.verified'))", (task.id, task.id)).fetchone()[0]
    decision = state["wait"] or task.status
    if decision == "ready" and state["run_id"] and kb._latest_event(conn, task.id, "objective_owner_eof", state["run_id"]):
        decision = "awaiting_owner_receipt"
    if event and event["kind"] in {"handoff_unresolved", "handoff_cancelled"} and decision == "dependency":
        decision = receipt.get("reason", "cancelled")
    return dict(resume_owner=task.assignee, decision=decision,
                last_event=event["kind"] if event else None, receipt=receipt,
                eligible_idle_seconds=max(0, end - eligible),
                seconds_since_progress=max(0, now - (last or task.created_at)),
                interventions=sum(e["kind"] in {"handoff_activated", "objective_resumed"} for e in events))


def authorize(conn, tid, rid, event_id):
    state = objectives.live(conn, tid, rid)
    if (not state or state["remaining_turns"] < 2 or state["remaining_stalls"] < 2 or state["event_id"] != event_id or state["judged"] or not objectives._allowance(state)
            or kb._latest_event(conn, tid, "handoff_waiting")
            or (conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='verification_waits'").fetchone()
                and conn.execute("SELECT 1 FROM verification_waits WHERE contract LIKE ? LIMIT 1 OFFSET 15",
                                 (PREFIX + "%",)).fetchone())):
        return None
    condition = state["contract"].get("return_on", {})
    if condition.get("kind") != "verified_producer":
        return None
    return dict(id=tid, run_id=rid, assignee=state["contract"]["assignee"], board=kb.get_current_board(),
                producer_board=condition["board"], producer=condition["task"], producer_run=condition["run"],
                expires=state["deadline"], contract=PREFIX + condition["attempt_sha256"])


def _binding(conn, grant, state):
    task = conn.execute("SELECT * FROM tasks WHERE id=?", (grant["id"],)).fetchone()
    return objectives._hash([tuple(task), state["attempt_sha256"], state["event_id"],
                             kb.parent_ids(conn, task["id"]), grant["checkpoint"], grant["board"]])


def park(conn, grant):
    # Same transaction as objective_state and the native block. No stop-to-registration gap.
    tid = grant["id"]
    grant["checkpoint"] = conn.execute("SELECT MAX(id) FROM task_events WHERE task_id=?", (tid,)).fetchone()[0]
    state = objectives.status(conn, tid)
    grant["fingerprint"] = _binding(conn, grant, state)
    handoff.register(conn, grant)


def _settled(conn, board, run, *, interrupted=False):
    tid, rid = run["task_id"], run["id"]
    if kb._latest_event(conn, tid, "worker_lost", rid):
        raise ValueError("lost ownership")
    if not owner._host_local_lock(run["claim_lock"]):
        raise ValueError("remote claim")
    if run["worker_pid"] and kb._pid_alive(run["worker_pid"]):
        raise Pending
    for row in conn.execute("SELECT payload FROM task_events WHERE task_id=? AND run_id=? "
                            "AND kind IN ('worker_bound','spawned')", (tid, rid)):
        data = objectives.parse_object(row[0])
        if type(data.get("pid")) is not int or data["pid"] <= 0 or kb._pid_alive(data["pid"]):
            raise Pending
    admissions = conn.execute("SELECT payload FROM task_events WHERE task_id=? AND run_id=? "
                              "AND kind='owner_admitted' LIMIT 2", (tid, rid)).fetchall()
    bound = kb._latest_event(conn, tid, "worker_bound", rid)
    if admissions:
        if len(admissions) != 1 or not bound:
            raise ValueError("ambiguous admission")
        binding = objectives.parse_object(bound[0])
        if binding.get("claim_lock") != run["claim_lock"]:
            raise ValueError("wrong interpreter")
        if not interrupted:
            result = kb._latest_event(conn, tid, "worker_result", rid)
            if not result:
                raise Pending
            completion = objectives.parse_object(result[0])
            if (completion.get("pid") != binding["pid"] or completion.get("claim_lock") != run["claim_lock"]
                    or type(completion.get("exit_code")) is not int or completion["exit_code"] != 0):
                raise ValueError("worker failed")
        data = objectives.parse_object(admissions[0][0])
        expected = 'kanban:' + json.dumps([board, tid, rid], separators=(',', ':'))
        if data.get("request_id") != expected:
            raise ValueError("wrong admission")
        if interrupted and not owner._owner_process_gone(data):
            raise Pending
        outcome = "interrupted" if interrupted else "completed"
        admission = owner._admission_row(data)
        if admission and admission[0] == "terminal" and admission[1] != outcome:
            raise ValueError("unexpected admission outcome")
        if admission != ("terminal", outcome):
            raise Pending
    elif interrupted or bound or kb._latest_event(conn, tid, "spawned", rid) or run["worker_pid"]:
        raise ValueError("missing admission")


def checkpoint(conn, grant, run):
    state = objectives.status(conn, grant["id"])
    condition = state["contract"].get("return_on", {}) if state else {}
    if (not state or state["remaining_turns"] < 2 or state["remaining_stalls"] < 2
            or state["wait"] != "dependency" or state["run_id"] != run["id"] or state["judged"]
            or not objectives._allowance(state) or state["deadline"] != grant["expires"]
            or condition.get("kind") != "verified_producer" or condition["board"] != grant["producer_board"]
            or condition["task"] != grant["producer"] or condition["run"] != grant["producer_run"]
            or grant["contract"] != PREFIX + condition["attempt_sha256"]
            or _binding(conn, grant, state) != grant["fingerprint"]):
        raise ValueError("stale objective checkpoint")
    _settled(conn, grant["board"], run)
    return condition


def _stamp(path):
    st = path.lstat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


class ProofFence:
    """Optimistic snapshot across boards, without a second writer lock.

    Read bytes only after quota admission, before acquiring the consumer writer.
    Checks on both sides of the consumer COMMIT bound the activation.
    A conflict rolls back the provisional claim or stops it before dispatch.
    """

    def __init__(self, stack):
        self.stack = stack
        self.files = {}

    def open(self, source):
        from contextlib import closing, nullcontext
        self.db = self.stack.enter_context(closing(handoff.connect_tracked(
            source.as_uri() + "?mode=ro", uri=True, timeout=0.2)))
        self.source = source
        self.identity = _stamp(source)
        self.version = self.db.execute("PRAGMA data_version").fetchone()[0]
        return nullcontext(self.db)

    def check(self):
        self.db.rollback()
        # Force a new pager read on the SAME connection before comparing the
        # connection-local counter, including commits to a WAL-only source.
        self.db.execute("SELECT id FROM task_events ORDER BY id DESC LIMIT 1").fetchone()
        if (any(_stamp(path) != stamp for path, stamp in self.files.items())
                or _stamp(self.source) != self.identity
                or self.db.execute("PRAGMA data_version").fetchone()[0] != self.version):
            raise Pending


def verify(conn, grant, condition, run, receipt, fence):
    state = objectives.status(conn, grant["producer"])
    if (not state or state["run_id"] != grant["producer_run"] or state["wait"] != "completed"
            or state["attempt_sha256"] != condition["attempt_sha256"]
            or objectives.endpoint(state, state["verified"]) != condition["endpoint"]
            or state["judged"] != objectives._decision(state, run["summary"], state["verified"])):
        raise ValueError("unverified outcome")
    event = conn.execute("SELECT id,created_at FROM task_events WHERE task_id=? AND run_id=? AND kind='completed' "
                         "ORDER BY id LIMIT 1", (grant["producer"], run["id"])).fetchone()
    if (not event or event["id"] <= state["event_id"]
            or conn.execute("SELECT 1 FROM task_events WHERE task_id=? AND id>? AND kind NOT IN "
                            "('worker_result','terminal_worker_reaped','spawned','commented') LIMIT 1",
                            (grant["producer"], event["id"])).fetchone()):
        raise ValueError("out of order result")
    _settled(conn, grant["producer_board"], run)
    metadata = objectives.parse_object(run["metadata"])["objective"]
    expected = set() if state["contract"].get("lane") == "decision" else state["contract"]["criteria"].keys()
    if not fence or not isinstance(metadata["evidence"], dict) or set(metadata["evidence"]) != expected:
        raise ValueError("missing evidence")
    # Bound total byte reads even if many criteria refer to the same file.
    remaining = 1024 * 1024
    for aid in metadata["evidence"].values():
        item = kb.get_attachment(conn, aid) if type(aid) is int else None
        if not item or item.task_id != grant["producer"] or type(item.size) is not int or not 0 < item.size <= remaining:
            raise ValueError("invalid handoff evidence size")
        remaining -= item.size
        path = Path(item.stored_path)
        if path.parent != kb.task_attachments_dir(item.task_id, board=grant["producer_board"]).resolve():
            raise ValueError("invalid evidence path")
        fence.files.setdefault(path, _stamp(path))
    actual = objectives._verify(conn, state, metadata["evidence"], board=grant["producer_board"])
    if (metadata["endpoint"] != condition["endpoint"] or actual.keys() != state["contract"]["criteria"].keys()
            or actual != state["verified"]):
        raise ValueError("missing evidence")
    return dict(receipt, endpoint=condition["endpoint"], attempt_sha256=condition["attempt_sha256"],
                evidence_sha256=objectives._hash(actual), completed_event=event["id"], completed_at=event["created_at"])


def requires_read_phase(conn, task):
    if task.objective_version is None:
        return False
    state = objectives.status(conn, task.id)
    condition = state["contract"].get("return_on", {})
    return (state["contract"].get("lane") == "decision" or condition.get("kind") == "interrupted_read_only"
            or bool(condition and kb._latest_event(conn, task.id, "handoff_activated", task.current_run_id)))


@contextmanager
def read_phase(context):
    """Only abrupt death *inside* this host-governed turn can authorize recovery.

    Commit the end fence before ordinary tools or goal processing can run.
    A graceful error, failed dispatch, judgment or later loss is never replayed.
    """
    from hermes_cli.kanban_db_connect import connect_closing, write_txn

    tid, rid = context["task_id"], context["run_id"]
    path = Path(context["db"])
    with connect_closing(path) as conn, write_txn(conn):
        state = objectives.live(conn, tid, rid)
        bound = owner._latest_run_event(conn, tid, "worker_bound")
        if (not state or bound.get("pid") != os.getpid() or bound.get("claim_lock") != context["claim_lock"]
                or not requires_read_phase(conn, kb.get_task(conn, tid))
                or kb._latest_event(conn, tid, "objective_read_started", rid)):
            raise ValueError("objective: stale reconciliation")
        marker = dict(event=state["event_id"], attempt=state["attempt_sha256"], pid=os.getpid(),
                      board=context["board"], workspace=kb.get_task(conn, tid).workspace_path)
        kb._append_event(conn, tid, "objective_read_started", marker, run_id=rid)
    policy = GovernedTurn(deadline=time.monotonic() + state["remaining_seconds"],
                          allowed_tools=frozenset({"kanban_show", "kanban_attachments", "kanban_heartbeat"}),
                          validate=lambda reply: len(reply) <= 2048)
    try:
        with governed_turn_scope(policy):
            yield
    finally:
        with connect_closing(path) as conn, write_txn(conn):
            lost = kb._latest_event(conn, tid, "objective_owner_eof", rid)
            if not lost:
                kb._append_event(conn, tid, "objective_read_finished", run_id=rid)
        if lost:
            raise InterruptedError("lost read owner")


def record_owner_eof(context):
    """The bound interpreter witnessed its owner's pipe close during the first read."""
    from contextlib import closing
    from hermes_cli.sqlite_safe_read import connect_tracked
    from hermes_cli.kanban_db_connect import write_txn

    tid, rid = context["task_id"], context["run_id"]
    # Use the native busy-retried boundary with a bounded per-attempt wait:
    # a wedged writer must not pin the orphan control thread indefinitely.
    with closing(connect_tracked(Path(context["db"]).as_uri() + "?mode=rw", uri=True, timeout=1.0)) as conn:
        conn.row_factory = sqlite3.Row
        # EOF can precede kernel process teardown. Check briefly without a board
        # transaction; a live owner closing the pipe is not a recovery grant.
        receipt = owner._owner_receipt(conn, tid)
        if not receipt or not kb._latest_event(conn, tid, "objective_read_started", rid):
            return
        for delay in (0, 0.025, 0.075, 0.15):
            time.sleep(delay)
            if owner._owner_process_gone(receipt):
                break
        else:
            return
        with write_txn(conn):
            row = kb._latest_event(conn, tid, "objective_read_started", rid)
            if not row or kb._latest_event(conn, tid, "objective_read_finished", rid):
                return
            marker = objectives.parse_object(row[0])
            state = objectives.live(conn, tid, rid)
            if (state and state["event_id"] == marker["event"] and marker["pid"] == os.getpid()
                    and receipt == owner._owner_receipt(conn, tid)):
                kb._append_event(conn, tid, "objective_owner_eof", marker, run_id=rid)


def evidence_phase(context):
    """A plan is not write authority. Allow only native, inline proof on this claim."""
    from hermes_cli.kanban_db_connect import connect_closing

    with connect_closing(Path(context["db"])) as conn:
        state = objectives.live(conn, context["task_id"], context["run_id"])
        if not state or not kb._latest_event(conn, context["task_id"], "objective_read_finished", context["run_id"]):
            raise ValueError("objective: missing reconciliation")
    proof_tools = {"kanban_show", "kanban_attachments", "kanban_heartbeat", "kanban_complete"}
    if state["contract"].get("lane") != "decision":
        proof_tools.add("kanban_attach")
    return governed_turn_scope(EvidenceTurn(
        deadline=time.monotonic() + state["remaining_seconds"], validate=lambda reply: len(reply) <= 2048,
        allowed_tools=frozenset(proof_tools),
    ))


def recover(conn, state):
    """Called inside native ready claim, after the normal cooldown/PR and parent guards."""
    tid, rid = state["task_id"], state["run_id"]
    if (handoff._restricted() or state["contract"].get("return_on") != {"kind": "interrupted_read_only"}
            or state["remaining_stalls"] <= 2 or state["remaining_turns"] < 2 or state["judged"]
            or kb._latest_event(conn, tid, "objective_resumed")):
        return False
    try:
        task, run = handoff._attempt(conn, tid, rid, state["contract"]["assignee"])
        if (task["status"] != "ready" or task["current_run_id"] is not None or task["worker_pid"] is not None
                or not task["consecutive_failures"] or run["status"] not in {"crashed", "reclaimed"}
                or run["status"] != run["outcome"]
                or not run["ended_at"] or task["claim_expires"] is not None):
            return False
        row = kb._latest_event(conn, tid, "objective_read_started", rid)
        marker = objectives.parse_object(row[0]) if row else {}
        eof = kb._latest_event(conn, tid, "objective_owner_eof", rid)
        if not eof or objectives.parse_object(eof[0]) != marker:
            return False
        bound = objectives.parse_object(kb._latest_event(conn, tid, "worker_bound", rid)[0])
        board = marker["board"]
        if (marker["event"] != state["event_id"] or marker["attempt"] != state["attempt_sha256"]
                or marker["pid"] != bound["pid"] or bound["claim_lock"] != run["claim_lock"]
                or marker["workspace"] != task["workspace_path"] or handoff._board(board) != objectives._board_path(conn)
                or kb._latest_event(conn, tid, "objective_read_finished", rid)
                or kb._latest_event(conn, tid, "worker_result", rid)
                or kb._latest_event(conn, tid, "worker_lost", rid)
                or handoff.check_respawn_guard(conn, tid)):
            return False
        stop = conn.execute("SELECT id,kind,run_id,created_at FROM task_events WHERE task_id=? "
                            "AND kind NOT IN ('spawned','respawn_guarded','terminal_worker_reaped') "
                            "ORDER BY id DESC LIMIT 1", (tid,)).fetchone()
        if stop["kind"] != run["outcome"] or stop["run_id"] != rid:
            return False
        if stop["kind"] == "reclaimed":
            expired = objectives.parse_object(kb._latest_event(conn, tid, "reclaimed", rid)[0])
            if (expired.get("stale_lock") != run["claim_lock"] or expired.get("host_local") is not True
                    or expired.get("termination_attempted") or expired["claim_expires"] >= expired["now"]):
                return False
        _settled(conn, board, run, interrupted=True)
    except Pending:
        # Keep the closed, already charged attempt. Native ready claim rechecks
        # the same receipt, without a second admission or an operator unblock.
        return None
    except (OSError, ValueError, TypeError, sqlite3.Error, LookupError, OverflowError, RecursionError):
        return False
    kb._append_event(conn, tid, "objective_resumed", dict(checkpoint=stop["id"], eligible_at=stop["created_at"],
                     prior_run=rid, attempt_sha256=marker["attempt"]), run_id=rid)
    objectives._save(conn, state, run_id=None, stalls=state["stalls"] + 1)
    return True
