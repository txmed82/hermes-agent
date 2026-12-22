"""Exercise the real Desktop creator, notifier, admission and drain. No renderer or provider."""
import asyncio
from contextlib import closing
from dataclasses import replace
import json

import pytest

from gateway.session_context import clear_session_vars, set_session_vars
from gateway.session_local import create_local_session
from hermes_cli import kanban_db as kb, kanban_db_connect as kbc, kanban_db_notify as notify
from persistence_assembly import close_stores_under
from tests.gateway.test_kanban_notifier import _run_one_notifier_tick
from tests.gateway.test_session_end_delegations import _admissions, _local
from tests.gateway.test_unviewed_completion_notes import _restart, _target
from tools import kanban_tools
from tui_gateway.server import _collect_kanban_notifications


async def _desktop(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_KANBAN_HOME', str(tmp_path))
    monkeypatch.setenv('HERMES_PROFILE', 'default')
    runner, authority, _, actor = await _local(tmp_path, monkeypatch)
    from gateway.owner_identity import host_owner_subject
    ref = create_local_session(authority, replace(actor, subject=host_owner_subject()),
                               dict(request_id='window', source='gui', model='fixture', toolsets=[]))
    target = _target(runner, authority, ref)
    assert kb.kanban_db_path().resolve().is_relative_to(tmp_path)
    tokens = set_session_vars(session_key=target, session_id=target, profile='default', source='desktop')
    try:
        result = json.loads(kanban_tools._handle_create({'title': 'fixture', 'assignee': 'default'}))
        assert result['ok'] and result['subscribed'], result
    finally:
        clear_session_vars(tokens)
    tid = result['task_id']
    with closing(kbc.connect()) as conn:
        task = kb.get_task(conn, tid)
        assert task and task.session_id == target
        sub = notify.list_notify_subs(conn, tid)[0]
        assert sub['chat_id'] == target
        assert sub['delivery_mode'] == 'wake'
    return runner, authority, ref, target, tid


async def _tick(runner, monkeypatch):
    runner._running = True
    with monkeypatch.context() as scoped:
        await _run_one_notifier_tick(scoped, runner)


def _complete(tid, text='fixture result'):
    with closing(kbc.connect()) as conn:
        assert kb.complete_task(conn, tid, summary=text, fire_lifecycle_hook=False)


@pytest.mark.asyncio
async def test_absent_desktop_receives_one_internal_turn_before_reconnect(tmp_path, monkeypatch):
    runner, authority, ref, target, tid = await _desktop(tmp_path, monkeypatch)
    try:
        assert not authority.sessions[ref.session_id].subscribers
        assert authority.persistence.bindings.end_idle(epoch=authority.epoch, session_id=ref.session_id,
                                                       target_id=target, reason='ws_orphan_reap')
        runner, authority = await _restart(tmp_path, monkeypatch, authority)
        assert ref.session_id not in authority.sessions
        runner.adapters.clear()  # no other open session supplied even a lazy local adapter
        authority._schedule = lambda ref: None
        _complete(tid)
        assert not _collect_kanban_notifications({'session_key': target, '_finalized': True})
        await _tick(runner, monkeypatch)
        assert _admissions(authority, ref), (list(runner.adapters), list(authority.sessions))
        seen = []

        async def handle(event):
            seen.append((event.source.chat_id, event.internal, event.text))
            return '[SILENT]'

        runner._handle_message = handle
        if _admissions(authority, ref):
            await authority._drain(ref)
        before_reconnect = list(seen)
        reconnect = _collect_kanban_notifications({'session_key': target})
        assert len(before_reconnect) == 1, (before_reconnect, reconnect)
        assert before_reconnect[0][:2] == (ref.session_id, True)
        assert tid in seen[0][2] and 'fixture result' in seen[0][2]
        assert not reconnect
        await _tick(runner, monkeypatch)
        assert [r['outcome'] for r in _admissions(authority, ref) if r] == ['completed']
    finally:
        close_stores_under(tmp_path)


def _sub(tid):
    with closing(kbc.connect()) as conn:
        return notify.list_notify_subs(conn, tid)[0]


def _mutate(sql, args=()):
    with closing(kbc.connect()) as conn, kb.write_txn(conn):
        conn.execute(sql, args)


@pytest.mark.asyncio
async def test_rejected_then_lost_ack_restarted_and_reconnected(tmp_path, monkeypatch):
    from gateway import desktop_kanban
    from persistence.core.errors import AuthorityRefusal
    runner, authority, ref, target, tid = await _desktop(tmp_path, monkeypatch)
    try:
        cursor = _sub(tid)['last_event_id']
        _complete(tid)
        calls = []

        async def reject(*args):
            calls.append('refused')
            raise AuthorityRefusal('runtime_draining')

        with monkeypatch.context() as scoped:
            scoped.setattr(authority, 'admit_automation', reject)
            await _tick(runner, scoped)
        assert calls == ['refused'] and not _admissions(authority, ref)
        assert _sub(tid)['last_event_id'] == cursor
        runner, authority = await _restart(tmp_path, monkeypatch, authority)
        authority._schedule = lambda ref: None

        def lost(item):
            calls.append('committed')
            raise OSError('lost ack')

        with monkeypatch.context() as scoped:
            scoped.setattr(desktop_kanban, '_ack', lost)
            await _tick(runner, scoped)
        assert calls[-1] == 'committed' and len(_admissions(authority, ref)) == 1
        assert _sub(tid)['last_event_id'] == cursor
        runner, authority = await _restart(tmp_path, monkeypatch, authority)
        authority._schedule = lambda ref: None
        seen = []

        async def handle(event):
            seen.append(event.message_id)

        runner._handle_message = handle
        _, notices = await asyncio.gather(_tick(runner, monkeypatch),
            asyncio.to_thread(_collect_kanban_notifications, {'session_key': target}))
        assert not notices and _sub(tid)['last_event_id'] > cursor
        await authority._drain(ref)
        _mutate("INSERT INTO task_events(task_id, kind, payload, created_at, run_id) "
                "SELECT task_id, kind, payload, created_at, run_id FROM task_events WHERE kind='completed'")
        await _tick(runner, monkeypatch)
        await authority._drain(ref)
        assert len(seen) == len(_admissions(authority, ref)) == 1
    finally:
        close_stores_under(tmp_path)


@pytest.mark.asyncio
async def test_busy_fifo_and_stale_completion_then_new_run(tmp_path, monkeypatch):
    from hermes_cli import active_sessions
    runner, authority, ref, target, tid = await _desktop(tmp_path, monkeypatch)
    try:
        _complete(tid, 'superseded')
        await _tick(runner, monkeypatch)
        live = authority.sessions[ref.session_id]
        with monkeypatch.context() as scoped:
            scoped.setattr(active_sessions, 'active_session_registry_snapshot', lambda **kw: [{'session_id': target}])
            verdict, _ = await authority._claim_next(ref, live)
            assert verdict == 'classic_busy'
        seen = []

        async def handle(event):
            seen.append(event.text)

        runner._handle_message = handle
        _mutate("UPDATE tasks SET status='ready' WHERE id=?", (tid,))
        await authority._drain(ref)
        assert not seen and _admissions(authority, ref)[0]['outcome'] == 'cancelled'
        _complete(tid, 'latest result')
        await _tick(runner, monkeypatch)
        await authority._drain(ref)
        assert len(seen) == 1 and 'latest result' in seen[0]
    finally:
        close_stores_under(tmp_path)


@pytest.mark.asyncio
@pytest.mark.parametrize('guard', ['muted', 'profile', 'unowned', 'tenant', 'other-session', 'closed', 'disabled',
                                   'no-adapter', 'reopened', 'retiring', 'unauthorized'])
async def test_no_fallback_or_cursor_loss(tmp_path, monkeypatch, guard):
    from hermes_cli import config
    from gateway.config import Platform
    from gateway import desktop_kanban
    runner, authority, ref, target, tid = await _desktop(tmp_path, monkeypatch)
    try:
        _complete(tid)
        if guard == 'muted':
            _mutate("UPDATE kanban_notify_subs SET delivery_mode='notify'")
        elif guard in ('profile', 'unowned'):
            _mutate('UPDATE kanban_notify_subs SET notifier_profile=?', ('other' if guard == 'profile' else None,))
        elif guard == 'tenant':
            _mutate("UPDATE tasks SET tenant='other'")
        elif guard == 'other-session':
            _mutate("UPDATE tasks SET session_id='different'")
        elif guard == 'closed':
            authority.persistence.sessions.end(target, 'tui_close')
        elif guard == 'disabled':
            monkeypatch.setattr(config, 'load_config', lambda: {'kanban': {'notify_in_gateway': False}})
        elif guard == 'no-adapter':
            runner.adapters.pop(Platform.LOCAL)
        elif guard == 'reopened':
            _mutate("UPDATE tasks SET status='ready'")
        elif guard == 'retiring':
            authority.retiring = True
        elif guard == 'unauthorized':
            monkeypatch.setattr(desktop_kanban, 'host_owner_subject', lambda: 'uid:other')
        cursor = _sub(tid)['last_event_id']
        await _tick(runner, monkeypatch)
        assert not _collect_kanban_notifications({'session_key': target})
        assert not _admissions(authority, ref)
        assert _sub(tid)['last_event_id'] == cursor
    finally:
        close_stores_under(tmp_path)


@pytest.mark.asyncio
async def test_secondary_home_automatic_drain_and_no_platform_ping(tmp_path, monkeypatch):
    from gateway.config import GatewayConfig, Platform
    from gateway.owner_identity import host_owner_subject
    from gateway.run import GatewayRunner
    from gateway.session_authorities import SessionAuthorities, async_owner_scope
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import SessionActor
    from hermes_constants import get_hermes_home
    from tests.gateway.fixtures.storage_handles import storage_handle
    from tests.gateway.test_kanban_notifier import RecordingAdapter

    root = tmp_path / '.hermes'
    home = root / 'profiles' / 'secondary'
    home.mkdir(parents=True)
    (home / 'config.yaml').write_text('{}')
    monkeypatch.setenv('HERMES_HOME', str(root))
    monkeypatch.setenv('HERMES_KANBAN_HOME', str(root))
    monkeypatch.setenv('HERMES_PROFILE', 'default')
    try:
        runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / 'sessions', multiplex_profiles=True))
        runner.session_authorities = registry = SessionAuthorities(root, multiplexed=True)
        runner._session_db = storage_handle(root)
        launch = await initialize_session_authority(runner, profile_id=str(root), instance_id='launch',
                                                    persistence=runner._session_db)
        registry.add(root, launch, name='default')
        registry.add(home, None, name='secondary')
        owner = await initialize_session_authority(runner, profile_id=str(home), instance_id='second', register=False,
                                                   persistence=storage_handle(home))
        registry.replace(home, owner)
        runner.adapters[Platform.TELEGRAM] = trap = RecordingAdapter()
        async with async_owner_scope(owner):
            actor = SessionActor(host_owner_subject(), str(home), frozenset({'session:create'}), 'socket')
            ref = create_local_session(owner, actor, dict(request_id='secondary', source='gui', model='fixture', toolsets=[]))
            target = owner.physical_target(ref)
            tokens = set_session_vars(session_key=target, session_id=target, profile='secondary', source='desktop',
                                      chat_type='dm')
            try:
                result = json.loads(kanban_tools._handle_create({'title': 'fixture', 'assignee': 'peer'}))
                assert result['ok'] and result['subscribed'], result
            finally:
                clear_session_vars(tokens)
        tid = result['task_id']
        assert _sub(tid)['notifier_profile'] == 'secondary' and _sub(tid)['delivery_mode'] == 'wake'
        _complete(tid)
        seen = []

        async def handle(event):
            seen.append((get_hermes_home(), event.source.profile, event.source.chat_id, event.internal))
            return '[SILENT]'

        runner._handle_message = handle
        await _tick(runner, monkeypatch)
        task = owner.sessions[ref.session_id].task
        if task is not None:
            await asyncio.wait_for(task, timeout=10)
        assert seen == [(home, 'secondary', ref.session_id, True)]
        assert not trap.sent and not trap.handled
        assert not launch.persistence.sessions.get(target)
    finally:
        close_stores_under(tmp_path)


@pytest.mark.asyncio
async def test_legacy_notify_is_not_wake_consent(tmp_path, monkeypatch):
    runner, authority, ref, target, tid = await _desktop(tmp_path, monkeypatch)
    try:
        _mutate("UPDATE kanban_notify_subs SET delivery_mode='notify', delivery_metadata=NULL")
        _complete(tid)
        await _tick(runner, monkeypatch)
        assert not _admissions(authority, ref)
        assert not _collect_kanban_notifications({'session_key': target, '_finalized': True})
        assert 'fixture result' in _collect_kanban_notifications({'session_key': target})[0]
    finally:
        close_stores_under(tmp_path)


@pytest.mark.asyncio
async def test_revocation_while_waiting_does_not_start_a_turn(tmp_path, monkeypatch):
    runner, authority, ref, _, tid = await _desktop(tmp_path, monkeypatch)
    try:
        with kbc.connect_closing() as conn:
            assert kb.block_task(conn, tid, reason='fixture block', kind='needs_input')
        await _tick(runner, monkeypatch)
        queued, = _admissions(authority, ref)
        assert queued and queued['status'] == 'queued' and 'fixture block' in queued['payload']['text']
        _mutate('DELETE FROM kanban_notify_subs')
        await authority._drain(ref)
        settled, = _admissions(authority, ref)
        assert settled and settled['outcome'] == 'cancelled'
    finally:
        close_stores_under(tmp_path)


def test_handoff_request_identity_preserves_delimiters():
    from gateway.desktop_kanban import Handoff, _request_target
    item = Handoff('board:segment', 'card:segment', 'default', 'creator', 0,
                   kb.Event(1, 'card:segment', 'completed', {}, 1, 2))
    assert _request_target(item.identity) == (item.board, item.task)
    assert item.identity != replace(item, board='board', task='segment:card:segment').identity
    assert _request_target('desktop-kanban:broken') is None


@pytest.mark.asyncio
async def test_status_bookkeeping_cannot_hide_a_completion_before_or_after_admission(tmp_path, monkeypatch):
    runner, authority, ref, _, tid = await _desktop(tmp_path, monkeypatch)
    try:
        _complete(tid)
        with kbc.connect_closing() as conn, kb.write_txn(conn):
            kb._append_event(conn, tid, 'status', {'status': 'done'})
        await _tick(runner, monkeypatch)
        assert len(_admissions(authority, ref)) == 1
        with kbc.connect_closing() as conn, kb.write_txn(conn):
            kb._append_event(conn, tid, 'status', {'status': 'done'})
        seen = []

        async def handle(event):
            seen.append(event.text)

        runner._handle_message = handle
        await authority._drain(ref)
        assert len(seen) == 1 and 'fixture result' in seen[0]
    finally:
        close_stores_under(tmp_path)
