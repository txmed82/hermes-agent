"""Native return path on disposable SQLite boards. No provider, credentials or real writes."""
import hashlib
import json
import os
from contextlib import ExitStack, contextmanager

import pytest

from hermes_cli import kanban_db as kb, kanban_db_dispatch as dispatch, objectives
from hermes_cli.kanban_db_connect import connect_closing

DATA = b"recovered bytes"
SPEC = dict(criteria={"artifact": {"check": "round trip", "sha256": hashlib.sha256(DATA).hexdigest()}},
            constraints="internal only", stop_rules="no external actions", endpoint="positive", max_stalls=4)


@pytest.fixture
def boards(tmp_path, monkeypatch):
    for key in list(os.environ):
        if key.startswith(("HERMES_KANBAN_", "HERMES_DELEGATED_")):
            monkeypatch.delenv(key)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(tmp_path / ".hermes"))
    monkeypatch.setenv("HERMES_PROFILE", "default")
    with ExitStack() as stack:
        for name in ("source", "target"):
            kb.create_board(name)
        yield tuple(stack.enter_context(connect_closing(board=name)) for name in ("source", "target"))


def new(conn, **spec):
    return kb.create_task(conn, title="verify output", created_by="default", assignee="default",
                          goal_mode=True, goal_max_turns=5, max_runtime_seconds=600, objective={**SPEC, **spec})


@contextmanager
def worker(conn, tid, board):
    task = kb.get_task(conn, tid)
    with pytest.MonkeyPatch.context() as mp:
        for key, val in dict(DB=conn.execute("PRAGMA database_list").fetchone()[2], BOARD=board,
                             TASK=tid, RUN_ID=task.current_run_id, CLAIM_LOCK=task.claim_lock).items():
            mp.setenv("HERMES_KANBAN_" + key, str(val))
        yield task.current_run_id


def finish(conn, tid, endpoint="positive"):
    with worker(conn, tid, "source") as run, pytest.MonkeyPatch.context() as mp:
        aid = kb.store_attachment_bytes(conn, tid, "result.bin", DATA)
        mp.setattr(objectives, "_ask", lambda *_a, **_kw: dict(verdict="done", endpoint=endpoint, criteria=["artifact"]))
        assert kb.complete_task(conn, tid, summary="verified", expected_run_id=run,
                                metadata={"objective": dict(endpoint=endpoint, evidence={"artifact": aid})})
        return aid


def arm(boards, endpoint="positive", **changes):
    source, target = boards
    producer = new(source, endpoint=endpoint)
    run = kb.claim_task(source, producer).current_run_id
    state = objectives.status(source, producer)
    condition = dict(kind="verified_producer", board="source", task=producer, run=run,
                     attempt_sha256=state["attempt_sha256"], endpoint=endpoint)
    consumer = new(target, return_on={**condition, **changes})
    kb.claim_task(target, consumer)
    return producer, consumer


def park(target, consumer, **response):
    with worker(target, consumer, "target") as run:
        state = objectives.status(target, consumer)
        payload = response or dict(wait="dependency", producer_run=state["contract"]["return_on"]["run"])
        step = objectives.stepper(consumer, run, os.environ["HERMES_KANBAN_DB"])
        assert step(json.dumps(payload)) is None
    assert kb.get_task(target, consumer).status == "blocked"
    assert kb.get_task(target, consumer).block_kind == "dependency"


def tick(conn, launches, **kwargs):
    return dispatch.dispatch_once(conn, board="target", spawn_fn=lambda task, *_, **__: launches.append(task.id), **kwargs)


def test_warned_producer_wait_preserves_receipt(boards):
    from agent.turn_explainers import FileMutationWarning

    source, target = boards
    producer, consumer = arm(boards)
    with worker(target, consumer, "target") as run:
        state = objectives.status(target, consumer)
        assert state
        text = json.dumps(dict(wait="dependency", producer_run=state["contract"]["return_on"]["run"]))
        step = objectives.stepper(consumer, run, os.environ["HERMES_KANBAN_DB"])
        assert step(FileMutationWarning.render(text, "failed edit", 1)) is None
        assert kb._latest_event(target, consumer, "objective_mutation_warning", run)
    launches = []
    tick(target, launches)
    assert not launches
    finish(source, producer)
    tick(target, launches)
    assert launches == [consumer]
    assert "File-mutation verifier" in "\n".join(objectives.notice(target, consumer))


@pytest.mark.parametrize("endpoint", ["positive", "negative"])
def test_exact_receipt_wakes_only_original_once_after_reload(boards, endpoint):
    source, target = boards
    producer, consumer = arm(boards, endpoint)
    park(target, consumer)
    launches = []
    tick(target, launches)
    assert not launches
    finish(source, producer, endpoint)
    with connect_closing(board="target") as cold:
        tick(cold, launches)
    tick(target, launches)
    assert launches == [consumer]
    state = objectives.status(target, consumer)
    assert state["turn"] == 2 and state["wait"] is None
    assert state["recovery"]["receipt"]["endpoint"] == endpoint
    assert state["recovery"]["interventions"] == 1
    assert "Verify before proceeding" in kb.build_worker_context(target, consumer)


def admission(conn, task, root, outcome="interrupted"):
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session, seed_admission
    request = "kanban:" + json.dumps(["target", task.id, task.current_run_id], separators=(",", ":"))
    store = open_persistence(profile_scope(home=root), eager=True)
    try:
        seed_session(store, "owner-session", "cli")
        seed_admission(store, "owner-session", request, "terminal", outcome)
    finally:
        store.close()
    kb._append_event(conn, task.id, "owner_admitted", dict(request_id=request, session_id="owner-session",
                     db=str(root / "state.db"), pid=3500001, birth=1), run_id=task.current_run_id)


def interrupt(conn, tmp_path, monkeypatch, *, outcome="interrupted", stopped=False, busy=False):
    import subprocess
    import sys
    tid = new(conn, return_on={"kind": "interrupted_read_only"})
    task = kb.claim_task(conn, tid)
    admission(conn, task, tmp_path, outcome)
    # Kill the interpreter in the governed phase, not after the close marker.
    with worker(conn, tid, "target") as run:
        probe = subprocess.run([sys.executable, "-c", """
import os
from agent.governed_turn import governed_tool_refusal
from hermes_cli import kanban_db as kb, objective_returns
from hermes_cli.kanban_db_connect import connect_closing
ctx = dict(task_id=os.environ['HERMES_KANBAN_TASK'], run_id=int(os.environ['HERMES_KANBAN_RUN_ID']),
           db=os.environ['HERMES_KANBAN_DB'], claim_lock=os.environ['HERMES_KANBAN_CLAIM_LOCK'], board='target')
with connect_closing() as c:
    kb._append_event(c, ctx['task_id'], 'worker_bound', dict(pid=os.getpid(), claim_lock=ctx['claim_lock'],
                     started_at='identity'), run_id=ctx['run_id'])
with objective_returns.read_phase(ctx):
    assert governed_tool_refusal('terminal') and governed_tool_refusal('delegate_task')
    assert governed_tool_refusal('kanban_show') is None
    from agent.managed_worker import WorkerControls
    import io
    import sys
    from unittest.mock import patch
    from threading import Event
    entered = Event()
    def gone(receipt):
        if entered.is_set():
            return True
        entered.set()
        return False
    with (patch('agent.managed_worker._die_with_owner'),
          patch('agent.managed_worker._drain_background_delegations'),
          patch('hermes_cli.kanban_owner_recovery._owner_process_gone', side_effect=gone)):
        pipe = io.BytesIO(b'{"type":"stop"}\\n' if sys.argv[1] == 'True' else b'')
        import sqlite3, time
        locker = sqlite3.connect(ctx['db'])
        if sys.argv[2] == 'True':
            locker.execute('BEGIN IMMEDIATE')
        controls = WorkerControls(None, 'route', pipe, kanban={**ctx, 'objective_read_phase': True})
        if locker.in_transaction:
            assert entered.wait(5)
            time.sleep(1.5)
            locker.rollback()
        locker.close()
        controls.reader.join(5)
        assert not controls.reader.is_alive()
    os._exit(29)
""", str(stopped), str(busy)], check=False, timeout=30, capture_output=True, text=True)
        assert probe.returncode == 29, probe.stderr
    import psutil
    assert bool(kb._latest_event(conn, tid, "objective_owner_eof", run)) != stopped, probe.stderr
    assert not psutil.pid_exists(3500000) and not psutil.pid_exists(3500001)
    dispatch._set_worker_pid(conn, tid, 3500000, run_id=run, claim_lock=task.claim_lock)
    monkeypatch.setattr(kb, "_resolve_crash_grace_seconds", lambda: 0)
    return tid


@pytest.mark.parametrize("busy", [False, True])
def test_interrupted_read_phase_resumes_once_without_refund(boards, tmp_path, monkeypatch, busy):
    _, target = boards
    tid = interrupt(target, tmp_path, monkeypatch, busy=busy)
    launches = []
    before = objectives.status(target, tid)
    with connect_closing(board="target") as cold:
        tick(cold, launches)
    assert launches == [tid]
    after = objectives.status(target, tid)
    assert after["run_id"] != before["run_id"] and after["deadline"] == before["deadline"]
    assert after["turn"] == 2 and after["stalls"] == 1
    assert after["recovery"]["interventions"] == 1
    assert kb.get_task(target, tid).consecutive_failures == 1
    assert kb.reclaim_task(target, tid)
    tick(target, launches)
    assert launches == [tid] and kb.get_task(target, tid).status == "blocked"


def test_lost_child_launch_keeps_debit_and_delayed_receipt_settles_only_once(boards):
    """The producer *is* the native child. Crash after Popen and before PID publication."""
    import subprocess
    import sys
    source, target = boards
    producer = new(source)
    routes, children, continuations = [], [], []

    def spawn(task, workspace, **_):
        routes.append("original" if not routes else "fallback")
        children.append(subprocess.Popen([sys.executable, "-c", """
import sys
from hermes_cli import kanban_db as kb
from hermes_cli.kanban_db_connect import connect_closing
from tests.hermes_cli.test_objective_returns import finish
with connect_closing(board='source') as conn:
    print('started', flush=True)
    sys.stdin.readline()
    finish(conn, sys.argv[1])
""", task.id], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
        raise SystemExit("dispatcher lost after launch")

    try:
        with pytest.raises(SystemExit, match="dispatcher lost"):
            dispatch.dispatch_once(source, board="source", spawn_fn=spawn)
        child, = children
        assert child.poll() is None
        state = objectives.status(source, producer)
        assert state["turn"] == 1 and not kb.get_task(source, producer).worker_pid
        consumer = new(target, return_on=dict(kind="verified_producer", board="source", task=producer,
                       run=state["run_id"], attempt_sha256=state["attempt_sha256"], endpoint="positive"))
        kb.claim_task(target, consumer)
        park(target, consumer)
        with connect_closing(board="source") as cold:
            for _ in range(2):
                dispatch.dispatch_once(cold, board="source", spawn_fn=spawn)
                tick(target, continuations)
            assert not continuations and objectives.status(cold, producer)["turn"] == 1
        stdout, stderr = child.communicate("deliver", timeout=30)
        assert child.returncode == 0 and "started" in stdout, stderr
        assert not kb.complete_task(source, producer, summary="duplicate", expected_run_id=state["run_id"])
        for _ in range(2):
            with connect_closing(board="target") as cold:
                tick(cold, continuations)
        assert routes == ["original"] and continuations == [consumer]
        assert len([e for e in kb.list_events(source, producer) if e.kind == "completed"]) == 1
        assert objectives.status(source, producer)["turn"] == 1
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)


@pytest.mark.parametrize("change", ["owner", "source_version", "archived", "status_only", "removed", "edited",
                                     "attempt", "endpoint", "expired", "reblocked", "pause", "cancel", "origin",
                                     "lost", "database", "wrong_claim", "no_admission", "wrong_run", "budget"])
def test_false_clear_is_not_authority(boards, change, tmp_path):
    import sqlite3
    from contextlib import closing
    source, target = boards
    producer, consumer = arm(boards, **({"attempt_sha256": "0" * 64} if change == "attempt" else {}))
    park(target, consumer)
    if change == "status_only":
        source.execute("UPDATE tasks SET status='done',current_run_id=NULL,claim_lock=NULL,claim_expires=NULL")
        source.execute("UPDATE task_runs SET status='completed',outcome='completed',ended_at=123")
        kb._append_event(source, producer, "completed", {"summary": "verified"}, run_id=1)
    else:
        aid = finish(source, producer)
    if change == "owner":
        target.execute("UPDATE tasks SET assignee='elsewhere'")
    elif change == "source_version":
        source.execute("UPDATE tasks SET objective_version=NULL")
    elif change == "archived":
        target.execute("UPDATE tasks SET status='archived'")
    elif change == "removed":
        from pathlib import Path
        Path(kb.get_attachment(source, aid).stored_path).unlink()
    elif change == "edited":
        source.execute("UPDATE task_runs SET summary='different'")
    elif change == "endpoint":
        source.execute("UPDATE task_runs SET metadata=replace(metadata,'positive','negative')")
    elif change == "expired":
        target.execute("UPDATE verification_waits SET expires=1")
    elif change == "reblocked":
        kb._append_event(target, consumer, "blocked", {"kind": "needs_input"})
    elif change == "pause":
        assert objectives.control(target, consumer, "pause")["wait"] == "paused"
    elif change == "cancel":
        from hermes_cli import handoff
        grant = target.execute("SELECT * FROM verification_waits").fetchone()
        handoff._consume(target, grant, "handoff_cancelled")
    elif change == "origin":
        source.execute("UPDATE tasks SET session_id='different'")
    elif change == "lost":
        kb._append_event(source, producer, "worker_lost", {}, run_id=1)
    elif change == "database":
        copy = tmp_path / "other.db"
        with closing(sqlite3.connect(copy)) as dest:
            source.backup(dest)
        source.close()
        copy.replace(kb.kanban_db_path(board="source"))
    elif change == "wrong_claim":
        source.execute("UPDATE task_runs SET claim_lock=claim_lock||'1'")
    elif change == "no_admission":
        kb._append_event(target, consumer, "worker_bound", {"pid": 3500002}, run_id=1)
    elif change == "wrong_run":
        target.execute("UPDATE verification_waits SET producer_run=producer_run+1")
    elif change == "budget":
        target.execute("UPDATE tasks SET goal_max_turns=1")
    launches = []
    tick(target, launches)
    tick(target, launches)
    assert not launches and len(kb.list_runs(target, consumer)) == 1


@pytest.mark.parametrize("reason", ["needs_input", "approval", "privacy", "spend", "external", "ambiguous_write",
                                    "study_stop", "exhausted", "kill", "authorization", "attempt_cap"])
def test_no_producer_authority_for_holds(boards, reason):
    source, target = boards
    producer, consumer = arm(boards)
    with worker(target, consumer, "target") as run:
        assert kb.block_task(target, consumer, reason=reason, kind="needs_input", expected_run_id=run)
    before = objectives.status(target, consumer)
    finish(source, producer)
    launches = []
    tick(target, launches)
    assert not launches and kb.get_task(target, consumer).status == "blocked"
    assert objectives.status(target, consumer)["event_id"] == before["event_id"]


@pytest.mark.parametrize("outcome", ["completed", "rejected", "failed"])
def test_loss_does_not_override_terminal_decisions(boards, tmp_path, monkeypatch, outcome):
    _, target = boards
    tid = interrupt(target, tmp_path, monkeypatch, outcome=outcome)
    launches = []
    tick(target, launches)
    assert not launches and objectives.status(target, tid)["turn"] == 1


def test_rollback_race_active_owner_and_independent_lane(boards, monkeypatch):
    from hermes_cli import handoff
    source, target = boards
    producer, consumer = arm(boards)
    with monkeypatch.context() as mp:
        mp.setattr(handoff, "register", lambda *_: pytest.fail("crash before grant"))
        with pytest.raises(pytest.fail.Exception):
            park(target, consumer)
    assert kb.get_task(target, consumer).status == "running"
    park(target, consumer)
    launches = []
    independent = kb.create_task(target, title="independent", assignee="default")
    tick(target, launches)
    assert launches == [independent]
    finish(source, producer)
    tick(target, launches, max_in_progress_per_profile=1)
    assert launches == [independent]
    with monkeypatch.context() as mp:
        mp.setattr(handoff, "check_respawn_guard", lambda *_: "infrastructure_cooldown")
        tick(target, launches)
        assert launches == [independent]
    with connect_closing(board="target") as peer:
        row, = handoff.candidates(peer, "target")
        with monkeypatch.context() as mp:
            mp.setattr(kb, "_claim_and_open_run", lambda *_a, **_kw: None)
            with pytest.raises(RuntimeError, match="claim lost"):
                handoff.claim(target, row, "target", None)
        assert kb.get_task(target, consumer).status == "blocked"
        assert objectives.status(target, consumer)["turn"] == 1
        tick(target, launches)
        assert handoff.claim(peer, row, "target", None) is None
    assert launches == [independent, consumer]
    assert len(kb.list_runs(target, consumer)) == 2


def test_heartbeat_is_not_progress_or_launch_authority(boards, monkeypatch):
    import time
    source, target = boards
    producer, consumer = arm(boards)
    task = kb.get_task(target, consumer)
    finish(source, producer)
    before = objectives.status(target, consumer)["recovery"]
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now + 40)
    assert kb.heartbeat_claim(target, consumer, claimer=task.claim_lock)
    launches = []
    tick(target, launches)
    after = objectives.status(target, consumer)["recovery"]
    assert after["seconds_since_progress"] >= before["seconds_since_progress"] + 40
    assert not launches and kb.get_task(target, consumer).current_run_id == task.current_run_id


@pytest.mark.parametrize("plan", [True, False])
def test_managed_receipt_and_read_only_return(boards, tmp_path, monkeypatch, plan):
    from gateway import session_kanban
    from agent.governed_turn import governed_tool_refusal
    from tests.gateway.test_session_kanban_turn_recovery import _Agent
    source, target = boards
    producer, consumer = arm(boards)
    task = kb.get_task(target, consumer)
    rid = task.current_run_id
    admission(target, task, tmp_path, "completed")
    binding = dict(pid=3500000, claim_lock=task.claim_lock)
    kb._append_event(target, consumer, "worker_bound", binding, run_id=rid)
    park(target, consumer)
    finish(source, producer)
    launches = []
    tick(target, launches)
    assert not launches
    kb._append_event(target, consumer, "worker_result", dict(binding, exit_code=0), run_id=rid)
    tick(target, launches)
    assert launches == [consumer]
    task = kb.get_task(target, consumer)
    from hermes_cli import objective_returns
    assert objective_returns.requires_read_phase(target, task)
    agent = _Agent([])
    calls = []

    def reconcile(*args, **kwargs):
        calls.append(1)
        assert all(governed_tool_refusal(tool) for tool in ("execute_code", "terminal", "delegate_task", "kanban_attach_url"))
        if len(calls) == 1:
            assert governed_tool_refusal("kanban_complete")
            if plan:
                return dict(completed=True, final_response=json.dumps(dict(failed_approach="not available",
                            hypothesis="write externally", next_check="send from terminal", evidence={})))
        else:
            assert not governed_tool_refusal("kanban_complete")
            from tools import kanban_tools
            reply = kanban_tools._handle_complete(dict(summary="send", metadata={"artifacts": ["unapproved"]}))
            assert "only inline evidence" in reply
        return dict(completed=True, final_response='{"wait":"ambiguous_write"}')

    monkeypatch.setattr(agent, "run_conversation", reconcile)
    with worker(target, consumer, "target") as run:
        kb._append_event(target, consumer, "worker_bound", dict(pid=os.getpid(), claim_lock=task.claim_lock), run_id=run)
        ctx = dict(db=os.environ["HERMES_KANBAN_DB"], board="target", task_id=consumer, run_id=run,
                   claim_lock=task.claim_lock, skills=[], goal_mode=True, goal_max_turns=5, goal_text="check",
                   context="", objective_version=1, objective_read_phase=True)
        session_kanban._run_task_turns(agent, {"text": "check"}, [], ctx)
    tick(target, launches)
    assert len(calls) == (2 if plan else 1) and launches == [consumer]
    assert objectives.status(target, consumer)["wait"] == "ambiguous_write"
    assert kb.get_task(target, consumer).status == "blocked"


@pytest.mark.parametrize("guard", ["live", "unfinished", "expired", "pr", "no_replay", "breaker", "stop"])
def test_interruption_fences(boards, tmp_path, monkeypatch, guard):
    _, target = boards
    tid = interrupt(target, tmp_path, monkeypatch, stopped=guard == "stop")
    rid = kb.get_task(target, tid).current_run_id
    if guard == "live":
        monkeypatch.setattr(kb, "_pid_alive", lambda *_: True)
    elif guard == "unfinished":
        kb._append_event(target, tid, "objective_read_finished", run_id=rid)
    elif guard == "expired":
        target.execute("UPDATE task_events SET payload=json_set(payload,'$.deadline',1) WHERE kind='objective_state'")
    elif guard == "pr":
        kb.add_comment(target, tid, author="default", body="https://github.com/demo/project/pull/4")
    elif guard == "breaker":
        target.execute("UPDATE tasks SET max_retries=1")
    elif guard == "no_replay":
        target.execute("DELETE FROM task_events WHERE kind='objective_read_started'")
    launches = []
    tick(target, launches)
    assert not launches and objectives.status(target, tid)["turn"] == 1


def test_restart_after_expired_lease_uses_same_fence(boards, tmp_path, monkeypatch):
    _, target = boards
    tid = interrupt(target, tmp_path, monkeypatch)
    target.execute("UPDATE tasks SET claim_expires=1")
    launches = []
    tick(target, launches)
    assert launches == [tid]


def test_late_owner_settlement_cannot_be_lost(boards, tmp_path, monkeypatch):
    from hermes_cli import kanban_owner_recovery as owner
    _, target = boards
    tid = interrupt(target, tmp_path, monkeypatch)
    launches = []
    with monkeypatch.context() as mp:
        mp.setattr(owner, "_admission_row", lambda _: ("unknown", None))
        tick(target, launches)
        tick(target, launches)
        assert not launches and objectives.status(target, tid)["turn"] == 1
        assert objectives.status(target, tid)["recovery"]["decision"] == "awaiting_owner_receipt"
    tick(target, launches)
    tick(target, launches)
    assert launches == [tid] and objectives.status(target, tid)["turn"] == 2


def test_invalidation_during_claim_rolls_back(boards, monkeypatch):
    source, target = boards
    producer, consumer = arm(boards)
    park(target, consumer)
    finish(source, producer)
    original = kb._claim_and_open_run

    def invalidate(*args, **kwargs):
        result = original(*args, **kwargs)
        source.execute("UPDATE tasks SET status='archived'")
        return result

    monkeypatch.setattr(kb, "_claim_and_open_run", invalidate)
    launches = []
    tick(target, launches)
    assert not launches and kb.get_task(target, consumer).status == "blocked"
    assert len(kb.list_runs(target, consumer)) == 1


@pytest.mark.parametrize("change", ["attachment", "producer_commit"])
def test_source_change_during_consumer_commit_stops_before_spawn(boards, monkeypatch, change):
    from hermes_cli import objective_returns
    source, target = boards
    producer, consumer = arm(boards)
    park(target, consumer)
    aid = finish(source, producer)
    original = objective_returns.ProofFence.check

    def invalidate(fence):
        original(fence)
        if target.in_transaction:
            if change == "producer_commit":
                source.execute("UPDATE tasks SET status='archived'")
            else:
                from pathlib import Path
                Path(kb.get_attachment(source, aid).stored_path).unlink()

    monkeypatch.setattr(objective_returns.ProofFence, "check", invalidate)
    launches = []
    tick(target, launches)
    tick(target, launches)
    assert not launches and kb.get_task(target, consumer).status == "blocked"
    assert objectives.status(target, consumer)["turn"] == 2
