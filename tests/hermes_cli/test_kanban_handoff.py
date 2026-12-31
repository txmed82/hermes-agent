"""Operator-only verification handoff on disposable boards."""
import json
import os
import subprocess
import sys
from contextlib import ExitStack

import pytest

from hermes_cli import kanban_db as kb, kanban_db_connect as db, kanban_db_dispatch as dispatch


@pytest.fixture
def pair(tmp_path, monkeypatch):
    for name in list(os.environ):
        if name.startswith(("HERMES_KANBAN_", "HERMES_DELEGATED_")):
            monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(tmp_path / ".hermes"))
    monkeypatch.setenv("HERMES_PROFILE_NAME", "default")
    with ExitStack() as stack:
        tasks = []
        for board in ("build", "verify"):
            kb.create_board(board)
            conn = stack.enter_context(db.connect_closing(board=board))
            tid = kb.create_task(conn, title=board, created_by="default", assignee="default",
                                 tenant="demo", goal_mode=board == "verify", board=board)
            tasks.append((conn, tid, kb.claim_task(conn, tid).current_run_id))
        yield tasks


def wait(pair, kind="dependency"):
    c, cid, cr = pair[1]
    assert kb.block_task(c, cid, kind=kind, reason="checkpoint", expected_run_id=cr)
    return kb.list_events(c, cid)[-1].id


def command(pair, event):
    (_, pid, pr), (_, cid, cr) = pair
    return ["--board", "verify", "handoff", cid, "--run-id", str(cr), "--blocked-event", str(event),
            "--from-board", "build", "--producer", pid, "--producer-run", str(pr), "--verify-only"]


def cli(*args):
    env = {k: os.environ[k] for k in ("HOME", "PATH", "HERMES_HOME", "HERMES_KANBAN_HOME")}
    return subprocess.run([sys.executable, "-m", "hermes_cli.main", "kanban", *args],
                          env=env, check=False, capture_output=True, text=True, timeout=30)


def test_watchless_dispatch(pair):
    (p, pid, pr), (c, cid, cr) = pair
    args = command(pair, wait(pair))
    shown = cli("--board", "verify", "show", cid, "--json")
    assert shown.returncode == 0, shown.stderr
    assert str(json.loads(shown.stdout)["events"][-1]["id"]) == args[7]
    assert kb.get_task(c, cid).status == "blocked"
    registered = cli(*args)
    assert registered.returncode == 0, registered.stderr
    assert kb.complete_task(p, pid, summary="private output", expected_run_id=pr)
    tick = subprocess.run([sys.executable, "-c", """
from hermes_cli import kanban_db_connect as db, kanban_db_dispatch as dispatch
with db.connect_closing(board='verify') as c:
    result = dispatch.dispatch_once(c, board='verify', spawn_fn=lambda *_, **__: None)
    print(result.spawned)
"""], check=False, capture_output=True, text=True, timeout=30)
    assert tick.returncode == 0, tick.stderr
    assert cid in tick.stdout
    task = kb.get_task(c, cid)
    assert task.status == "running" and task.current_run_id != cr and task.goal_mode
    prompt = kb.build_worker_context(c, cid)
    assert "Verify before proceeding" in prompt and pid in prompt and "private output" not in prompt
    assert cli(*args).returncode != 0


def test_ordinary_wait_stays_sticky(pair):
    (p, pid, pr), (c, cid, _) = pair
    wait(pair)
    assert kb.complete_task(p, pid, summary="finished", expected_run_id=pr)
    assert not dispatch.dispatch_once(c, board="verify", spawn_fn=lambda *_, **__: None).spawned
    assert kb.get_task(c, cid).status == "blocked"
    assert kb.list_events(c, cid)[-1].payload["rekind_reason"] == "no_open_parent"


def register(pair, event, **overrides):
    from argparse import Namespace
    from hermes_cli.handoff import command as invoke
    (_, pid, pr), (_, cid, cr) = pair
    args = dict(board="verify", task_id=cid, blocked_event=event, run_id=cr, from_board="build",
                producer=pid, producer_run=pr, verify_only=True)
    return invoke(Namespace(**{**args, **overrides}))


def finish(pair):
    p, pid, pr = pair[0]
    assert kb.complete_task(p, pid, summary="private output", expected_run_id=pr)


def tick(pair, **kwargs):
    c, cid, _ = pair[1]
    dispatch.dispatch_once(c, board="verify", spawn_fn=lambda *_, **__: None, **kwargs)
    return kb.get_task(c, cid).status


def test_cancel_leaves_sticky_checkpoint(pair):
    c, cid, cr = pair[1]
    event = wait(pair)
    register(pair, event)
    cancel = cli("--board", "verify", "cancel-handoff", cid, "--run-id", str(cr))
    assert cancel.returncode == 0, cancel.stderr
    finish(pair)
    assert tick(pair) == "blocked"
    assert kb.list_events(c, cid)[-1].kind == "handoff_cancelled"
    with pytest.raises(ValueError, match="stale checkpoint"):
        register(pair, event)


def test_retry_retains_verification_without_replaying_release(pair):
    c, cid, _ = pair[1]
    register(pair, wait(pair))
    finish(pair)

    def fail(*_):
        raise RuntimeError("synthetic spawn failure")

    dispatch.dispatch_once(c, board="verify", spawn_fn=fail)
    assert kb.get_task(c, cid).status == "ready"
    assert tick(pair) == "running"
    assert "Verify before proceeding" in kb.build_worker_context(c, cid)
    assert sum(e.kind == "handoff_activated" for e in kb.list_events(c, cid)) == 1


def test_completion_before_registration_pause_and_replay(pair):
    c, cid, _ = pair[1]
    event = wait(pair)
    finish(pair)
    register(pair, event)
    with pytest.raises(ValueError, match="prior registration"):
        register(pair, event)
    assert tick(pair, dry_run=True) == tick(pair, max_spawn=0) == "blocked"
    assert tick(pair) == "running"
    assert sum(e.kind == "handoff_activated" for e in kb.list_events(c, cid)) == 1


@pytest.mark.parametrize("kind", [None, "needs_input", "capability", "transient"])
def test_never_converts_other_holds(pair, kind):
    with pytest.raises(ValueError, match="dependency-only"):
        register(pair, wait(pair, kind))
    finish(pair)
    assert tick(pair) == "blocked"


@pytest.mark.parametrize("change", ["blocked", "missing", "archived", "retry", "reopened", "owner", "claim",
                                    "goal", "parent", "edited", "producer-contract", "paused", "stale-worker"])
def test_changed_wait_cannot_release(pair, change, monkeypatch):
    (p, pid, pr), (c, cid, _) = pair
    register(pair, wait(pair))
    assert tick(pair) == "blocked"
    if change in ("blocked", "retry"):
        assert kb.block_task(p, pid, kind="needs_input", expected_run_id=pr)
        if change == "retry":
            assert kb.unblock_task(p, pid)
            second = kb.claim_task(p, pid)
            assert kb.complete_task(p, pid, summary="new", expected_run_id=second.current_run_id)
    else:
        finish(pair)
        if change == "missing":
            p.execute("DELETE FROM tasks WHERE id=?", (pid,))
        elif change == "archived":
            kb.remove_board("build", archive=True)
        elif change == "reopened":
            p.execute("UPDATE tasks SET status='ready'")
        elif change == "owner":
            p.execute("UPDATE tasks SET assignee='other'")
        elif change == "claim":
            c.execute("UPDATE tasks SET claim_lock='busy'")
        elif change == "goal":
            c.execute("UPDATE tasks SET goal_mode=0")
        elif change == "parent":
            parent = kb.create_task(c, title="local", assignee="default", tenant="demo")
            kb.link_tasks(c, parent_id=parent, child_id=cid)
        elif change == "edited":
            c.execute("UPDATE tasks SET body='changed'")
        elif change == "producer-contract":
            p.execute("UPDATE tasks SET completion_contract='org/project'")
        elif change == "paused":
            c.execute("UPDATE tasks SET status='scheduled'")
        elif change == "stale-worker":
            monkeypatch.setattr(kb, "_worker_alive", lambda *_: True)
            monkeypatch.setattr(dispatch, "reap_terminal_workers", lambda *_a, **_kw: [])
            c.execute("UPDATE task_runs SET worker_pid=99999999")
    assert tick(pair) in {"scheduled", "blocked", "todo"}
    assert not any(e.kind == "handoff_activated" for e in kb.list_events(c, cid))
    assert any(e.kind == "handoff_unresolved" for e in kb.list_events(c, cid))


@pytest.mark.parametrize("change, error", [("tenant", "provenance"), ("creator", "same-owner"),
                                            ("origin", "origin"), ("run", "same-owner"), ("pin", "operator"),
                                            ("worker", "operator"), ("same", "board mismatch"),
                                            ("delegated", "operator"), ("event", "stale checkpoint")])
def test_wrong_scope(pair, monkeypatch, change, error):
    (p, _, _), (_, _, cr) = pair
    event = wait(pair)
    opts = {}
    if change == "tenant":
        p.execute("UPDATE tasks SET tenant='other'")
    elif change == "creator":
        p.execute("UPDATE tasks SET created_by='other'")
    elif change == "origin":
        p.execute("UPDATE tasks SET session_id='different'")
    elif change == "run":
        opts["run_id"] = cr + 1
    elif change == "same":
        opts["from_board"] = "verify"
    elif change == "event":
        event += 1
    else:
        key = {"worker": "HERMES_KANBAN_TASK", "pin": "HERMES_KANBAN_DB",
               "delegated": "HERMES_DELEGATED_CHILD_CONTEXT"}[change]
        monkeypatch.setenv(key, "pinned")
    with pytest.raises((ValueError, PermissionError), match=error):
        register(pair, event, **opts)


def test_colliding_task_ids_and_delivery(pair, monkeypatch):
    from hermes_cli import kanban_db_notify as notify

    (p, pid, _), (c, cid, cr) = pair
    monkeypatch.setattr(kb, "_new_task_id", lambda: pid)
    shadow = kb.create_task(c, title="shadow", assignee="default", created_by="default", tenant="demo")
    assert kb.complete_task(c, shadow, summary="not the producer")
    route = dict(task_id=cid, platform="test", chat_id="original", thread_id="thread")
    notify.add_notify_sub(c, **route)
    register(pair, wait(pair))
    assert tick(pair) == "blocked"
    finish(pair)
    assert tick(pair) == "running"
    assert not kb.complete_task(c, cid, summary="stale", expected_run_id=cr)
    assert kb.complete_task(c, cid, summary="verified", expected_run_id=kb.get_task(c, cid).current_run_id)
    _, events = notify.unseen_events_for_sub(c, **route, kinds=["completed"])
    assert [e.payload["summary"] for e in events] == ["verified"]
    assert not p.execute("SELECT 1 FROM kanban_notify_subs").fetchone()


def test_dispatch_race_and_crash_rollback(pair, monkeypatch):
    from hermes_cli import handoff
    c, cid, _ = pair[1]
    register(pair, wait(pair))
    finish(pair)
    with db.connect_closing(board="verify") as other:
        row, = handoff.candidates(other, "verify")
        with monkeypatch.context() as m:
            m.setattr(kb, "_claim_and_open_run", lambda *_a, **_kw: None)
            with pytest.raises(RuntimeError, match="claim lost"):
                handoff.claim(c, row, "verify", None)
        assert tick(pair) == "running"
        assert handoff.claim(other, row, "verify", None) is None
        assert len(kb.list_runs(c, cid)) == 2


@pytest.mark.parametrize("accepted", [True, False])
def test_contract_binding(pair, monkeypatch, accepted):
    from hermes_cli import kanban_pr_acceptance_store as store
    (p, pid, pr), (c, cid, _) = pair
    url = "https://github.com/demo/example/pull/12"
    p.execute("UPDATE tasks SET completion_contract='demo/example'")
    register(pair, wait(pair))
    monkeypatch.setattr(store, "collect_acceptance", lambda *_a, **_kw: {
        "ok": True, "pr_url": url, "head_sha": "a" * 40, "classification": "success", "detail": "private"})
    assert kb.complete_task(p, pid, summary="work", metadata={"published_pr": url}, expected_run_id=pr)
    if not accepted:
        p.execute("DELETE FROM task_events WHERE kind='pr_acceptance'")
        assert tick(pair) == "blocked"
    else:
        assert tick(pair) == "running"
        receipt, = [e.payload for e in kb.list_events(c, cid) if e.kind == "handoff_activated"]
        assert receipt == dict(board="build", task=pid, run=pr, pr=url, head="a" * 40)


def test_expired_checkpoint(pair):
    c, cid, _ = pair[1]
    register(pair, wait(pair))
    c.execute("UPDATE verification_waits SET expires=0")
    finish(pair)
    assert tick(pair) == "blocked"
    assert kb.list_events(c, cid)[-1].kind == "handoff_unresolved"


def test_replaced_database(pair, tmp_path):
    import sqlite3
    from contextlib import closing

    p, _, _ = pair[0]
    register(pair, wait(pair))
    finish(pair)
    copy = tmp_path / "copy.db"
    with closing(sqlite3.connect(copy)) as dest:
        p.backup(dest)
    p.close()
    copy.replace(kb.kanban_db_path(board="build"))
    assert tick(pair) == "blocked"


@pytest.mark.parametrize("condition", ["cooldown", "busy"])
def test_transient_dispatch_skip_retries(pair, monkeypatch, condition):
    import sqlite3
    from hermes_cli import handoff

    c, cid, _ = pair[1]
    register(pair, wait(pair))
    finish(pair)
    with monkeypatch.context() as m:
        if condition == "cooldown":
            m.setattr(handoff, "check_respawn_guard", lambda *_: "rate_limit_cooldown")
        else:
            def busy(*_a, **_kw):
                exc = sqlite3.OperationalError("database is locked")
                exc.sqlite_errorcode = sqlite3.SQLITE_BUSY
                raise exc
            m.setattr(handoff, "connect_tracked", busy)
        assert tick(pair) == "blocked"
    assert kb.list_events(c, cid)[-1].kind == "handoff_waiting"
    assert tick(pair) == "running"


@pytest.mark.parametrize("skip", ["skipped_nonspawnable", "respawn_guarded"])
def test_dispatch_bookkeeping_does_not_revoke_checkpoint(pair, monkeypatch, skip):
    c, cid, _ = pair[1]
    register(pair, wait(pair))
    finish(pair)
    with monkeypatch.context() as m:
        if skip == "skipped_nonspawnable":
            m.setattr(dispatch, "_profile_exists_fn", lambda: lambda _: False)
        else:
            m.setattr(dispatch, "check_respawn_guard", lambda *_a, **_kw: "infrastructure_cooldown")
        assert tick(pair) == "blocked"
        assert kb.list_events(c, cid)[-1].kind == skip
    assert tick(pair) == "running"


@pytest.mark.parametrize("activity", ["note", "edit"])
def test_only_mutations_of_the_authorized_task_invalidate_wait(pair, activity):
    c, cid, _ = pair[1]
    register(pair, wait(pair))
    if activity == "note":
        kb.add_comment(c, cid, "default", "Still waiting on build")
    else:
        kb.edit_task(c, cid, body="different instructions")
        assert kb.get_task(c, cid).body == "different instructions"
    finish(pair)
    assert tick(pair) == ("running" if activity == "note" else "blocked")
    outcomes = [e.kind for e in kb.list_events(c, cid) if e.kind in {"handoff_activated", "handoff_unresolved"}]
    assert outcomes == ["handoff_activated" if activity == "note" else "handoff_unresolved"]
