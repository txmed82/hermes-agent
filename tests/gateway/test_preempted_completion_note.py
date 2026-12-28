"""A foreground command a mid-turn message cut off never wakes a turn of its own after the reply.

Under ``busy_input_mode: steer`` a message sent while the terminal tool waits on a foreground
command preempts the wait: the live process is moved to the background (``adopt_local``) and the
turn answers the new message and ends. When the process exited later, its completion admission ran
as a fresh turn, because a watched session runs every completion and an unwatched one resumes the
parent on a process exit: the user saw the agent say it was done, then start thinking again. The
completion is now a note the next turn reads. The process is not killed, and the agent can still
``process_manage wait`` on it inside the turn that cut it off.

The same file encodes the busy-steer ``queued`` decision: Desktop and Ink mark every mid-turn send
``queued``, so ``queued`` alone still steers; an explicit CLI ``/queue`` sends ``hold`` and waits.
"""
import asyncio
import subprocess
import sys
from types import SimpleNamespace

import pytest

from tests.gateway.test_busy_stop_steer_admissions import (
    ACTOR, REF, _admit_automation_rows, _authority, _completion_notes, _install_note_aware_turn, _install_turn,
    _submit)
from tests.waiting import async_wait_until, wait_until


async def _settle(authority, live, request_id):
    authority._schedule_admitted(REF)
    row = None
    for _ in range(250):
        row = authority.persistence.admissions.find(principal_id='automation:route', session_id='s',
                                                     request_id=request_id)
        if row is not None and row.status == 'terminal':
            break
        await asyncio.sleep(0.02)
    if live.task is not None:
        await asyncio.wait_for(live.task, 5)
    return row


def _completion(proc_id, marker, **descriptor):
    return (f'["completion","{proc_id}",1.0]', f'[IMPORTANT: Background process {proc_id} completed.] {marker}',
            {'display_kind': 'process_complete', 'display_text': f'Background Process Finished: {proc_id}',
             'resumes_parent': True, **descriptor})


@pytest.mark.asyncio
async def test_a_preempted_process_exit_after_the_reply_is_a_note_not_a_new_turn(tmp_path, monkeypatch):
    """The reported flow: the steered turn replied and ended with a viewer attached, then the
    cut-off command exited. Its completion is written as a note; no second turn starts."""
    db, authority, connection, live = _authority(tmp_path, monkeypatch, busy_mode='steer')
    started, stop, executed, agents = asyncio.Event(), asyncio.Event(), [], []
    _install_note_aware_turn(monkeypatch, authority, started, stop, executed, agents)
    live.subscribers['viewer'] = ACTOR  # the user is watching the chat, as in Bot Chat
    request_id, text, descriptor = _completion('proc_cut', 'RESULT_CUT', preempted=True)
    with db:
        await _submit(connection, REF, 'run-1', 'run the long command')
        await asyncio.wait_for(started.wait(), 5)
        steer = await _submit(connection, REF, 'steer-1', 'actually, what time is it?')
        assert authority.persistence.admissions.get(admission_id=steer['admission_id']).intent == 'steer'
        stop.set()  # the turn answers the steered message and ends
        await asyncio.wait_for(live.task, 5)
        assert authority._handle(REF).execution_state == 'idle'

        _admit_automation_rows(authority, REF, (request_id, text, descriptor))
        row = await _settle(authority, live, request_id)
        assert row is not None and row.status == 'terminal', 'the completion settled as a note'
        assert executed == ['run-1'], 'the cut-off command finishing must not start a new turn'
        assert authority._handle(REF).execution_state == 'idle'
        notes = _completion_notes(authority, 's', 'RESULT_CUT')
        assert len(notes) == 1 and notes[0]['display_kind'] == 'process_complete'

        # The user's next message runs as usual and reads the note as context.
        await _submit(connection, REF, 'next', 'and the command?')
        await async_wait_until(lambda: executed == ['run-1', 'next'], timeout=5, what='the next user turn runs')


@pytest.mark.asyncio
async def test_a_preempted_completion_with_no_live_session_state_is_still_a_note(tmp_path, monkeypatch):
    """``note_if_unviewed`` with the session's live record gone: the preempted exit is noted, not
    reopened for a turn (an ordinary completion with no live state still runs as one)."""
    from gateway import session_completion_notes as notes

    db, authority, _connection, _live = _authority(tmp_path, monkeypatch, busy_mode='steer')
    reopened = []

    async def reopen(_authority, ref):
        reopened.append(ref.session_id)
    monkeypatch.setattr(notes, 'reopen_for_turn', reopen)
    cut = _completion('proc_gone', 'RESULT_GONE', preempted=True)
    plain = _completion('proc_plain', 'RESULT_PLAIN')
    with db:
        rows = _admit_automation_rows(authority, REF, cut, plain)
        del authority.sessions['s']
        payloads = [{'admission_id': row.admission_id, 'request_id': row.request_id, 'payload': row.payload,
                     'principal_id': row.principal_id} for row in rows]
        assert await notes.note_if_unviewed(authority, REF, payloads[0]) == ''
        assert len(_completion_notes(authority, 's', 'RESULT_GONE')) == 1
        assert await notes.note_if_unviewed(authority, REF, payloads[1]) is None
        assert reopened == ['s']


@pytest.mark.asyncio
async def test_a_background_process_the_agent_started_still_wakes_a_watched_turn(tmp_path, monkeypatch):
    """Control: an ordinary ``terminal(background=true, notify_on_complete=true)`` exit keeps
    waking the watched session, so only the cut-off command changed."""
    db, authority, _connection, live = _authority(tmp_path, monkeypatch, busy_mode='steer')
    started, stop, executed, agents = asyncio.Event(), asyncio.Event(), [], []
    _install_note_aware_turn(monkeypatch, authority, started, stop, executed, agents)
    live.subscribers['viewer'] = ACTOR
    request_id, text, descriptor = _completion('proc_bg', 'RESULT_BG')
    with db:
        stop.set()
        _admit_automation_rows(authority, REF, (request_id, text, descriptor))
        await _settle(authority, live, request_id)
        assert executed == [request_id]
        assert _completion_notes(authority, 's', 'RESULT_BG') == []


def test_the_preempted_flag_rides_from_the_adopted_process_to_its_completion(tmp_path, monkeypatch):
    """``adopt_local`` (yield-to-background, only reached by a mid-turn message) marks the session
    and its completion notice; the flag survives a checkpoint, and a normal spawn has none."""
    monkeypatch.setenv('HERMES_HOME', str(tmp_path / 'hermes-home'))
    import terminal_backends.process_registry as pr

    assert 'preempted' in pr._CHECKPOINT_FIELDS
    registry = pr.ProcessRegistry()
    proc = subprocess.Popen([sys.executable, '-c', 'print("slept")'], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True)
    session = registry.adopt_local(proc, command='sleep 75 && echo slept', cwd=str(tmp_path))
    assert session.preempted is True
    wait_until(lambda: not registry.completion_queue.empty(), timeout=30, what='the completion notice')
    notice = registry.completion_queue.get_nowait()
    assert notice['type'] == 'completion' and notice['session_id'] == session.id
    assert notice['preempted'] is True
    assert pr.ProcessSession(id='proc_x', command='x').preempted is False


def test_a_retained_receipt_keeps_preempted_for_a_pruned_session(tmp_path, monkeypatch):
    """The watcher reads a session pruned from the live registry back from its receipt; the flag
    must survive there too, and a receipt written before the flag existed still loads."""
    import json

    monkeypatch.setenv('HERMES_HOME', str(tmp_path / 'hermes-home'))
    monkeypatch.setenv('HERMES_SESSION_ID', 'chat-1')
    from terminal_backends.process_registry import ProcessSession
    from terminal_backends.process_registry_results import load_completed_results, save_completed_result

    for sid, preempted in (('proc_cut', True), ('proc_plain', False)):
        save_completed_result(ProcessSession(id=sid, command='sleep 75', parent_session_id='chat-1',
                                             exited=True, exit_code=0, preempted=preempted))
    receipts = tmp_path / 'hermes-home' / 'logs' / 'process-results'
    assert 'preempted' not in json.loads((receipts / 'proc_plain.json').read_text())
    loaded = load_completed_results()
    assert loaded['proc_cut'].preempted is True and loaded['proc_plain'].preempted is False


def test_the_gateway_completion_event_and_admission_metadata_carry_preempted():
    from gateway.config import Platform
    from gateway.run_notifications import GatewayNotificationsMixin, _watch_notification_metadata

    def event(preempted):
        session = SimpleNamespace(command='sleep 75 && echo slept', output_buffer='slept\n', exit_code=0,
                                  completion_reason='exited', termination_source='', started_at=1.0,
                                  task_id='', owner_task_id='', preempted=preempted)
        return GatewayNotificationsMixin._build_process_completion_event({}, session, 'proc_cut')

    local = SimpleNamespace(platform=Platform.LOCAL)
    cut = event(True)
    assert cut['preempted'] is True
    assert _watch_notification_metadata(cut, local)['completion_preempted'] is True
    plain = event(False)
    assert 'preempted' not in plain
    assert 'completion_preempted' not in _watch_notification_metadata(plain, local)


def test_a_coalesced_completion_batch_is_preempted_only_when_every_process_in_it_was_cut_off():
    """One admission covers a short-window batch, so one plain exit in it keeps the batch a turn."""
    from unittest.mock import AsyncMock

    from tests.gateway.test_completion_delivery import AdmittingHandler, _completion_event, _runner

    def deliver(*preempted):
        runner = _runner(SimpleNamespace(handle_message=AdmittingHandler()))
        runner._deliver_completion_notification = AsyncMock(return_value=True)
        events = [dict(_completion_event(started_at=float(i), session_id=f'proc_{i}'), **({'preempted': True} if cut else {}))
                  for i, cut in enumerate(preempted)]

        async def _exercise():
            return await asyncio.gather(*(runner._enqueue_process_completion_notification(f'event-{i}', evt)
                                          for i, evt in enumerate(events)))
        assert asyncio.run(_exercise()) == [True] * len(events)
        return runner._deliver_completion_notification.await_args.args[1]

    assert deliver(True, True)['preempted'] is True
    assert 'preempted' not in deliver(True, False)
    assert 'preempted' not in deliver(False, True)


def test_a_waiting_completion_folds_a_new_one_only_when_both_or_neither_were_cut_off():
    """The FIFO-tail fold builds the joined admission from the NEW completion's metadata: folding a
    plain exit into a preempted one (or the reverse) would turn a waking result into a note, or a
    note into a turn. Mixed pairs stay separate admissions."""
    from gateway.session_automation import _folds_with

    card = {'display_kind': 'process_complete'}
    assert _folds_with(card, dict(card))
    assert _folds_with({**card, 'preempted': True}, {**card, 'completion_preempted': True})
    assert not _folds_with({**card, 'preempted': True}, dict(card))
    assert not _folds_with(card, {**card, 'completion_preempted': True})
    assert not _folds_with(card, {'display_kind': 'async_delegation_complete'})


def test_the_admission_descriptor_stores_preempted_and_refuses_anything_but_true(monkeypatch):
    from gateway import session_automation
    from persistence import AuthorityRefusal

    monkeypatch.setattr(session_automation, '_local_automation_owner',
                        lambda *_a: (SimpleNamespace(session_id='parent'), None))
    entry = SimpleNamespace(session_key='route', session_id='parent')

    def snapshot(metadata):
        return session_automation.snapshot_local_automation(
            None, None, SimpleNamespace(metadata=metadata, text='done'), 'identity', entry)[0]['local_automation_v1']

    assert snapshot({'completion_preempted': True})['preempted'] is True
    assert 'preempted' not in snapshot({})
    for value in (False, 'yes', 1, None):
        with pytest.raises(AuthorityRefusal) as refused:
            snapshot({'completion_preempted': value})
        assert refused.value.reason == 'invalid_params'


@pytest.mark.asyncio
async def test_busy_steer_steers_a_queued_send_but_holds_an_explicit_cli_queue(tmp_path, monkeypatch):
    """Desktop (``queueAdmission``) and Ink send every mid-turn message with ``queued: true``; under
    busy=steer those are the messages that must cut in, so ``queued`` alone steers. The CLI's
    ``/queue`` sends ``hold: true`` as well and waits behind the running turn."""
    db, authority, connection, _live = _authority(tmp_path, monkeypatch, busy_mode='steer')
    started, stop, executed, agents = asyncio.Event(), asyncio.Event(), [], []
    _install_turn(monkeypatch, authority, started, stop, executed, agents)
    with db:
        await _submit(connection, REF, 'run-1', 'first turn')
        await asyncio.wait_for(started.wait(), 5)
        desktop = await connection.submit(REF, {'session_id': 's', 'text': 'cut in', 'submission_id': 'desk-1',
                                                'queued': True})
        held = await connection.submit(REF, {'session_id': 's', 'text': 'after this turn',
                                             'submission_id': 'cli-1', 'queued': True, 'hold': True})
        rows = {r.request_id: r for r in authority.persistence.admissions.list(session_id='s', pending_only=False)}
        assert rows['desk-1'].intent == 'steer' and agents[0].steers == [('cut in', desktop['admission_id'])]
        assert rows['cli-1'].intent == 'queue' and rows['cli-1'].status == 'queued'
        assert held['admission_id'] == rows['cli-1'].admission_id
        stop.set()
        await async_wait_until(lambda: executed == ['run-1', 'cli-1'], timeout=5, what='the held prompt runs next')


def test_the_cli_queue_sends_hold(monkeypatch):
    from hermes_cli import gateway_queue

    calls = []

    class Store:
        def call(self, method, **params):
            calls.append((method, params))
            return {'admission_id': 'adm-1'}

    state = SimpleNamespace(queued_inputs={}, queued_at={}, pending_seq=0, mark_own=lambda _s: None)
    monkeypatch.setattr(gateway_queue, '_state', lambda _cli, _store: state)
    assert gateway_queue.submit_queued(SimpleNamespace(session_id='s'), Store(), 'later') == 'adm-1'
    assert calls[0][0] == 'prompt.submit'
    assert calls[0][1]['queued'] is True and calls[0][1]['hold'] is True
