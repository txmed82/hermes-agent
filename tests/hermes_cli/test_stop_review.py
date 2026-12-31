"""Disposable managed attempts. No viewer, provider, adapter or spawned agent."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from hermes_cli import kanban, kanban_db as kb, kanban_db_dispatch as dispatcher, kanban_db_notify as notify
from hermes_cli.kanban_db_connect import connect_closing
from hermes_cli.kanban_parser import build_parser
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session, settle_claim


@pytest.fixture
def board(tmp_path, monkeypatch):
    for key in list(os.environ):
        if key.startswith(("HERMES_KANBAN_", "HERMES_DELEGATED_", "HERMES_SESSION_")):
            monkeypatch.delenv(key)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    home = tmp_path / "fixture"
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setenv("HERMES_PROFILE", "default")
    kb.create_board("sample")
    assert kb.kanban_db_path("sample").resolve().is_relative_to(tmp_path)
    with connect_closing(board="sample") as conn:
        yield conn


# Exercise the real private interpreter binding, stop writer and trailing exit
# receipt without running a model. The two pipes are explicit phase barriers.
_WORKER = """
import json, sys
from gateway import session_kanban
from hermes_cli import kanban_db as kb
from hermes_cli.kanban_db_connect import connect_closing
ctx = json.loads(sys.argv[1])
session_kanban.bind_worker_context(dict(policy=dict(source='kanban', kanban_json=sys.argv[1])))
print('bound', flush=True)
mode = input()
with connect_closing() as c:
    if mode == 'done':
        assert kb.complete_task(c, ctx['task_id'], summary='known checkpoint', expected_run_id=ctx['run_id'])
    else:
        assert kb.block_task(c, ctx['task_id'], reason='known checkpoint', kind='needs_input',
                             expected_run_id=None if mode == 'manual' else ctx['run_id'])
print('closed', flush=True)
code = input()
if code != 'crash':
    session_kanban._record_worker_result(ctx, int(code), 'private output')
"""


@contextmanager
def attempt(conn, *, repeat=True, limit=None):
    home = kb.kanban_home()
    tid = kb.create_task(conn, title="fixture", created_by="default", assignee="default",
                         session_id="origin", tenant="sample", board="sample", max_runtime_seconds=limit)
    notify.add_notify_sub(conn, task_id=tid, platform="tui", chat_id="origin", delivery_mode="notify")
    if repeat:
        first = kb.claim_task(conn, tid)
        assert kb.block_task(conn, tid, reason="earlier checkpoint", kind="needs_input",
                             expected_run_id=first.current_run_id)
        assert kb.unblock_task(conn, tid)
    task = kb.claim_task(conn, tid)
    rid = task.current_run_id
    request = "kanban:" + json.dumps(["sample", tid, rid], separators=(",", ":"))
    store = open_persistence(profile_scope(home=home), eager=True)
    try:
        seed_session(store, "origin", "cli")
        seed_session(store, "fixture", "cli")
        epoch = store.runtime.begin_epoch(instance_id="fixture")
        store.admissions.admit(epoch=epoch, principal_id="fixture", session_id="fixture",
                               request_id=request, payload={"text": "fixture"})
        claim = store.admissions.claim(epoch=epoch, session_id="fixture")
    finally:
        store.close()
    kb._append_event(conn, tid, "owner_admitted", dict(request_id=request, session_id="fixture",
                     db=str(home / "state.db"), pid=os.getpid(), birth=1), run_id=rid)
    ctx = dict(db=str(kb.kanban_db_path("sample")), board="sample", task_id=tid, run_id=rid,
               profile="default", claim_lock=task.claim_lock, workspace=str(home), workspaces_root=str(home),
               branch=None, tenant="sample", goal_mode=False, max_runtime_seconds=None)
    with subprocess.Popen([sys.executable, "-c", _WORKER, json.dumps(ctx)], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as worker:
        try:
            assert worker.stdout.readline().strip() == "bound"
            worker.claim = claim
            yield task, worker
        finally:
            if worker.poll() is None:
                worker.kill()
                worker.wait(timeout=10)


def stop(worker, mode="block"):
    print(mode, file=worker.stdin, flush=True)
    assert worker.stdout.readline().strip() == "closed"


def finish(worker, code="0", outcome="completed"):
    print(code, file=worker.stdin, flush=True)
    assert worker.wait(timeout=15) == 0
    store = open_persistence(profile_scope(home=kb.kanban_home()), eager=True)
    try:
        settle_claim(store, worker.claim, outcome)
    finally:
        store.close()


def tick(conn, **options):
    result = dispatcher.dispatch_once(conn, board="sample", spawn_fn=lambda *_: pytest.fail("unexpected spawn"),
                                      **options)
    assert not result.spawned and not result.skipped_locked


def test_detached(board):
    with attempt(board) as (task, worker):
        kb.add_comment(board, task.id, "worker", "--verify-only stop-review arm")
        stop(worker)
        finish(worker)
        tick(board)
        assert kb.get_task(board, task.id).status == "triage"
        assert [e.kind for e in kb.list_events(board, task.id)][-2:] == ["block_loop_detected", "worker_result"]
        assert notify.list_notify_subs(board, task.id)[0]["delivery_mode"] == "notify"
        assert not board.execute("SELECT name FROM sqlite_master WHERE name='stop_reviews'").fetchone()
        assert arm(task) != 0  # no retroactive consent


def cli(task, action, *more, board="sample"):
    parser = argparse.ArgumentParser()
    build_parser(parser.add_subparsers())
    return kanban.kanban_command(parser.parse_args([
        "kanban", "--board", board, "stop-review", action, task.id, "--run-id", str(task.current_run_id), *more]))


def arm(task, expected=b"known checkpoint", origin=b"origin", **kwargs):
    return cli(task, "arm", "--verify-only", "--tenant", "sample",
               "--origin-sha256", hashlib.sha256(origin).hexdigest(),
               "--expected-sha256", hashlib.sha256(expected).hexdigest(), **kwargs)


@pytest.mark.parametrize("mode, column", [("repeat", "triage"), ("block", "blocked"), ("done", "done")])
def test_verify_once_on_cold_tick(board, mode, column, capsys):
    with attempt(board, repeat=mode == "repeat") as (task, worker):
        assert arm(task) == 0
        assert arm(task) != 0  # lost arm response: read back, do not renew
        stop(worker, mode)
        tick(board)
        assert board.execute("SELECT state FROM stop_reviews").fetchone()[0] == "armed"
        finish(worker)
        before = kb.get_task(board, task.id), kb.list_events(board, task.id), notify.list_notify_subs(board, task.id)
        with connect_closing(board="sample") as cold:
            tick(cold, dry_run=True)
            assert cold.execute("SELECT state FROM stop_reviews").fetchone()[0] == "armed"
        # Consume in another interpreter, discard its response and reopen.
        subprocess.run([sys.executable, "-c", """
from hermes_cli import kanban_db as kb, kanban_db_dispatch as dispatch
from hermes_cli.kanban_db_connect import connect_closing

def refuse(*args, **kwargs):
    raise AssertionError("unexpected worker")

with kb.pin_first_board_resolution(), connect_closing(board="sample") as c:
    result = dispatch.dispatch_once(c, board="sample", spawn_fn=refuse)
    assert not result.spawned and not result.skipped_locked
"""], check=True, timeout=30, stdout=subprocess.DEVNULL)
        receipt = board.execute("SELECT * FROM stop_reviews").fetchone()
        assert receipt["state"] == "verified"
        assert receipt["stop_id"] == before[1][-2].id
        assert receipt["matched"] == 1
        assert receipt["prior_match"] == (0 if mode == "repeat" else None)
        tick(board)
        assert [tuple(r) for r in board.execute("SELECT * FROM stop_reviews")] == [tuple(receipt)]
        assert before[0].status == column
        assert before == (kb.get_task(board, task.id), kb.list_events(board, task.id), notify.list_notify_subs(board, task.id))
        capsys.readouterr()
        assert cli(task, "status") == 0
        proof = json.loads(capsys.readouterr().out)
        assert proof["state"] == "verified" and proof["matched"] and proof["status"] == column
        assert "private" not in str(proof) and "checkpoint" not in str(proof)
        assert arm(task) != 0

def state(conn):
    return conn.execute("SELECT state FROM stop_reviews").fetchone()[0]


def test_only_exact_unpinned_operator(board, monkeypatch):
    from agent.delegation_context import delegated_child_context
    from dataclasses import replace
    with attempt(board) as (task, worker):
        assert arm(task, origin=b"other") != 0
        peer = kb.create_task(board, title="fixture", created_by="default", assignee="default",
                              tenant="sample", session_id="origin", board="sample")
        assert arm(replace(task, id=peer)) != 0
        assert kb.archive_task(board, peer)
        assert arm(replace(task, current_run_id=task.current_run_id - 1)) != 0
        assert cli(task, "arm", "--verify-only", "--origin-sha256", hashlib.sha256(b"origin").hexdigest(),
                   "--expected-sha256", "0" * 64) != 0  # tenant omitted
        assert cli(task, "arm", "--tenant", "sample", "--origin-sha256", hashlib.sha256(b"origin").hexdigest(),
                   "--expected-sha256", "0" * 64) != 0
        kb.create_board("other")
        assert arm(task, board="other") != 0
        with delegated_child_context():
            assert arm(task) != 0
        for key, value in [("HERMES_KANBAN_BOARD", "sample"), ("HERMES_KANBAN_TASK", task.id),
                           ("HERMES_PROFILE", "foreign"), ("HERMES_SESSION_SOURCE", "cron"),
                           ("HERMES_KANBAN_RUN_ID", str(task.current_run_id)), ("HERMES_TENANT", "other"),
                           ("HERMES_SESSION_ID", "other")]:
            with monkeypatch.context() as m:
                m.setenv(key, value)
                assert arm(task) != 0, key
        assert arm(task) == 0
        assert cli(task, "cancel") == 0
        assert arm(task) != 0
        stop(worker)
        finish(worker)
        tick(board)
        assert state(board) == "cancelled"


@pytest.mark.parametrize("fault", ["manual", "interrupted", "crash", "nonzero", "edited", "hold", "archived",
                                   "new_run", "expired", "assignment", "tenant", "fingerprint", "purpose", "late"])
def test_refuse(board, fault, monkeypatch):
    from hermes_cli import stop_review
    with attempt(board, limit=60) as (task, worker):
        assert arm(task) == 0
        stop(worker, fault)
        finish(worker, {"crash": "crash", "nonzero": "1"}.get(fault, "0"),
               "interrupted" if fault == "interrupted" else "completed")
        changes = {
            "edited": lambda: kb.edit_task(board, task.id, body="changed"),
            "archived": lambda: kb.archive_task(board, task.id),
            "assignment": lambda: kb.assign_task(board, task.id, "other"),
            "hold": lambda: kb.add_comment(board, task.id, "operator", "pause"),
            "tenant": lambda: board.execute("UPDATE tasks SET tenant='other'"),
            "late": lambda: board.execute("UPDATE task_runs SET ended_at=started_at+61"),
        }
        if fault in changes:
            assert changes[fault]()
        elif fault == "new_run":
            assert kb.unblock_task(board, task.id)
            assert kb.claim_task(board, task.id)
            assert kb.block_task(board, task.id, reason="new")
        elif fault == "expired":
            monkeypatch.setattr(stop_review, "_now", lambda: task.started_at + 86401)
        elif fault in ("purpose", "fingerprint"):
            board.execute(f"UPDATE stop_reviews SET {fault}='changed'")
        before = kb.get_task(board, task.id)
        tick(board)
        assert state(board) == {"expired": "expired", "crash": "armed"}.get(fault, "invalid")
        assert kb.get_task(board, task.id) == before


def test_duplicate_and_busy(board, monkeypatch):
    from hermes_cli import stop_review
    calls = []
    verify = stop_review._verify

    def count(pointer, expected):
        calls.append(pointer)
        return verify(pointer, expected)

    monkeypatch.setattr(stop_review, "_verify", count)
    with attempt(board) as (task, worker):
        assert arm(task, expected=b"different") == 0
        stop(worker)
        finish(worker)
        tick(board, max_spawn=0)
        assert state(board) == "armed" and not calls
        for event in kb.list_events(board, task.id)[-2:]:
            kb._append_event(board, task.id, event.kind, event.payload, run_id=event.run_id)
        dispatcher.dispatch_once(board, board="other", spawn_fn=lambda *_: pytest.fail())
        assert not calls and state(board) == "armed"
        busy = kb.create_task(board, title="busy", assignee="default")
        assert kb.claim_task(board, busy)
        tick(board, max_in_progress_per_profile=1)
        assert not calls and state(board) == "armed"
        assert kb.block_task(board, busy, reason="hold")
        tick(board)
        tick(board)
        assert len(calls) == 1 and state(board) == "verified"
        assert not board.execute("SELECT matched FROM stop_reviews").fetchone()[0]
        assert "known checkpoint" not in str(calls)

@pytest.mark.parametrize("renew", [True, False])
def test_lease_at_stop(board, renew):
    import time
    with attempt(board) as (task, worker):
        assert arm(task) == 0
        if renew:
            dispatcher._set_worker_pid(board, task.id, worker.pid, run_id=task.current_run_id, claim_lock=task.claim_lock)
        board.execute("UPDATE tasks SET claim_expires=1")
        board.execute("UPDATE task_runs SET claim_expires=1 WHERE ended_at IS NULL")
        if renew:
            kb._extend_live_stale_claim(board, board.execute("SELECT * FROM tasks").fetchone(), int(time.time()))
        stop(worker)
        finish(worker)
        tick(board)
        assert state(board) == ("verified" if renew else "invalid")
        assert kb.get_task(board, task.id).status == "triage"


def test_revocation_during_owner_read(board, monkeypatch):
    import persistence_assembly as persistence
    with attempt(board) as (task, worker):
        assert arm(task) == 0
        stop(worker)
        finish(worker)
        reader = persistence.open_persistence_reader

        def cancel_first(*a, **kw):
            assert not board.in_transaction
            assert cli(task, "cancel") == 0
            return reader(*a, **kw)

        monkeypatch.setattr(persistence, "open_persistence_reader", cancel_first)
        tick(board)
        assert state(board) == "cancelled"


def test_cannot_cancel_expired(board, monkeypatch):
    from hermes_cli import stop_review
    with attempt(board) as (task, worker):
        assert arm(task) == 0
        monkeypatch.setattr(stop_review, "_now", lambda: task.started_at + 90000)
        assert cli(task, "cancel") != 0
        assert cli(task, "status") == 0
        assert state(board) == "expired"
        stop(worker)
        finish(worker)

def test_a_far_future_expiry_is_invalid_not_expired(board):
    from hermes_cli import stop_review

    with attempt(board) as (task, worker):
        assert arm(task) == 0
        stop(worker)
        finish(worker)
        board.execute("UPDATE stop_reviews SET expires=expires+?", (stop_review._LIFETIME + 120,))
        tick(board)
        assert state(board) == "invalid"


def test_foreign_armed_rows_do_not_starve_allowed_review(board):
    from hermes_cli import stop_review

    with attempt(board) as (task, worker):
        assert arm(task) == 0
        stop(worker)
        finish(worker)
        board.execute(stop_review._TABLE)
        for i in range(4):
            board.execute(
                "INSERT INTO stop_reviews(task_id,run_id,board,owner,purpose,expected,expires,fingerprint) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (f"foreign-{i}", 9000 + i, "sample", "foreign", stop_review._PURPOSE, "0" * 64, 1, "fp"))
        tick(board)
        assert board.execute("SELECT state FROM stop_reviews WHERE task_id=?", (task.id,)).fetchone()[0] == "verified"


def test_pending_candidates_do_not_crowd_the_reconcile_window(board, monkeypatch):
    from hermes_cli import stop_review

    with attempt(board) as (task, worker):
        assert arm(task) == 0
        stop(worker)
        finish(worker)
        board.execute(stop_review._TABLE)
        for i in range(4):
            board.execute(
                "INSERT INTO stop_reviews(task_id,run_id,board,owner,purpose,expected,expires,fingerprint,stop_id) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (f"pending-{i}", 9100 + i, "sample", "default", stop_review._PURPOSE, "0" * 64,
                 stop_review._now() + 3600, "fp", 1))
        original = stop_review._owner_ready

        def owner_ready(conn, grant):
            if grant["task_id"].startswith("pending-"):
                raise stop_review._Pending
            return original(conn, grant)

        monkeypatch.setattr(stop_review, "_owner_ready", owner_ready)
        tick(board)
        assert board.execute("SELECT state FROM stop_reviews WHERE task_id=?", (task.id,)).fetchone()[0] == "verified"


def test_foreign_armed_rows_are_filtered_before_row_selection(board, monkeypatch):
    from hermes_cli import stop_review

    calls = []

    def allowed(owner):
        calls.append(owner)
        return owner == "default"

    monkeypatch.setattr(dispatcher, "_profile_exists_fn", lambda: allowed)
    with attempt(board) as (task, worker):
        assert arm(task) == 0
        stop(worker)
        finish(worker)
        board.execute(stop_review._TABLE)
        for i in range(100):
            board.execute(
                "INSERT INTO stop_reviews(task_id,run_id,board,owner,purpose,expected,expires,fingerprint) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (f"foreign-{i}", 9200 + i, "sample", "foreign", stop_review._PURPOSE, "0" * 64, 1, "fp"))
        calls.clear()
        tick(board)
        assert board.execute("SELECT state FROM stop_reviews WHERE task_id=?", (task.id,)).fetchone()[0] == "verified"
        assert calls == ["default", "foreign"]


def test_evidence_pending_does_not_consume_the_reconcile_budget(board, monkeypatch):
    from hermes_cli import stop_review

    with attempt(board) as (task, worker):
        assert arm(task) == 0
        stop(worker)
        finish(worker)
        board.execute(stop_review._TABLE)
        for i in range(4):
            board.execute(
                "INSERT INTO stop_reviews(task_id,run_id,board,owner,purpose,expected,expires,fingerprint,stop_id) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (f"pending-{i}", 9100 + i, "sample", "default", stop_review._PURPOSE, "0" * 64,
                 stop_review._now() + 3600, "fp", 1))
        original_owner, original_evidence = stop_review._owner_ready, stop_review._evidence

        def owner_ready(conn, grant):
            return True if grant["task_id"].startswith("pending-") else original_owner(conn, grant)

        def evidence(conn, grant):
            if grant["task_id"].startswith("pending-"):
                raise stop_review._Pending
            return original_evidence(conn, grant)

        monkeypatch.setattr(stop_review, "_owner_ready", owner_ready)
        monkeypatch.setattr(stop_review, "_evidence", evidence)
        tick(board)
        assert board.execute("SELECT state FROM stop_reviews WHERE task_id=?", (task.id,)).fetchone()[0] == "verified"


@pytest.mark.parametrize("valid", [False, True])
def test_launcher_published_after_stop(board, valid):
    with attempt(board) as (task, worker):
        assert arm(task) == 0
        stop(worker)
        dispatcher._set_worker_pid(board, task.id, worker.pid, run_id=task.current_run_id,
                                   claim_lock=task.claim_lock if valid else "foreign")
        finish(worker)
        tick(board)
        assert state(board) == ("verified" if valid else "invalid")


def test_expiry_inside_arm(board, monkeypatch):
    from hermes_cli import stop_review
    owner = stop_review._owner
    with attempt(board) as (task, worker):
        def expire(*args):
            owner(*args)
            monkeypatch.setattr(stop_review, "_now", lambda: task.claim_expires + 1)

        monkeypatch.setattr(stop_review, "_owner", expire)
        assert arm(task) != 0
        stop(worker)
        finish(worker)


def test_owner_fills_cap_during_read(board, monkeypatch):
    from hermes_cli import stop_review
    with attempt(board) as (task, worker):
        assert arm(task) == 0
        stop(worker)
        finish(worker)
        original = stop_review._owner_ready

        def occupy(*args):
            ready = original(*args)
            busy = kb.create_task(board, title="other work", assignee="default")
            assert kb.claim_task(board, busy)
            return ready

        monkeypatch.setattr(stop_review, "_owner_ready", occupy)
        tick(board, max_in_progress_per_profile=1)
        assert state(board) == "armed"


def test_removed_stop_evidence(board):
    with attempt(board) as (task, worker):
        assert arm(task) == 0
        stop(worker)
        finish(worker)
        board.execute("DELETE FROM task_events WHERE id=(SELECT stop_id FROM stop_reviews)")
        tick(board)
        assert state(board) == "invalid"
        assert kb.get_task(board, task.id).status == "triage"
