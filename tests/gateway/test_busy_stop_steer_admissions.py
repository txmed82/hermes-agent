"""Busy-input control on the owner path: Stop clears the queue and steer mode steers the live turn.

A desktop/Pantheon ``prompt.submit`` used to admit every mid-turn message as ``intent='queue'``
whatever ``display.busy_input_mode`` said, and ``session.interrupt`` only stopped the running turn:
each queued message then started its own turn right after the Stop. These tests drive the real
SessionAuthority, its FIFO drain and SQLite ledger with a disposable session.
"""
import asyncio
from types import SimpleNamespace

import pytest

from gateway.session_authority import LiveSession, SessionAuthority
from gateway.session_contract import SessionActor, SessionRef
from gateway.session_controls import AuthorityConnection
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import storage_handle
from tests.gateway.test_session_authority_cancel_settlement import _wire_turn_agent

ACTOR = SessionActor('human', 'owned', frozenset({'session:submit', 'session:control'}), 'cli')
REF = SessionRef('owned', 's')


class TurnAgent:
    def __init__(self, stop, interrupt_releases=True):
        self.stop = stop
        self.interrupt_releases = interrupt_releases
        self.interrupted = False
        self.steers = []

    def interrupt(self, *args, **kwargs):
        self.interrupted = True
        if self.interrupt_releases:
            self.stop.set()

    def clear_interrupt(self, *args, **kwargs):
        self.interrupted = False

    def steer(self, text, ticket=None):
        self.steers.append((text, ticket))
        return True

    def withdraw_steer(self, ticket):
        return False


def _authority(tmp_path, monkeypatch, busy_mode='steer'):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    persistence = storage_handle(tmp_path)
    seed_session(persistence, 's', 'test')
    epoch = persistence.runtime.begin_epoch(instance_id='current')
    runner = SimpleNamespace(_draining=False, config=SimpleNamespace(multiplex_profiles=False),
                             _adapter_for_source=lambda source: None)
    authority = SessionAuthority(runner, profile_id='owned', instance_id='current', epoch=epoch,
                                 persistence=persistence)
    live = LiveSession(SimpleNamespace(platform=None, user_id='human'), 'route')
    live.busy_input_mode = busy_mode
    authority.sessions['s'] = live
    connection = AuthorityConnection(authority, object(), {'user_id': 'human'})
    connection.subscriptions['s'] = 'test-subscription'
    return storage_handle(tmp_path), authority, connection, live


def _install_turn(monkeypatch, authority, started, stop, executed, agents, interrupt_releases=True):
    from gateway import session_finite

    async def execute(authority, ref, row):
        agent = TurnAgent(stop, interrupt_releases=interrupt_releases)
        agents.append(agent)
        _wire_turn_agent(authority, row['generation'], agent)
        executed.append(row['request_id'])
        if len(executed) == 1:
            started.set()
        await asyncio.wait_for(stop.wait(), 5)
        return 'stopped' if agent.interrupted else 'done'
    monkeypatch.setattr(session_finite, 'execute_finite_admission', execute)


def _submit(connection, ref, submission_id, text):
    return connection.submit(ref, {'session_id': ref.session_id, 'text': text,
                                   'submission_id': submission_id})


@pytest.mark.asyncio
async def test_stop_cancels_the_queued_messages_and_leaves_the_session_idle(tmp_path, monkeypatch):
    db, authority, connection, live = _authority(tmp_path, monkeypatch, busy_mode='queue')
    started, stop, executed, agents = asyncio.Event(), asyncio.Event(), [], []
    _install_turn(monkeypatch, authority, started, stop, executed, agents)

    with db:
        running = await _submit(connection, REF, 'run-1', 'first turn')
        await asyncio.wait_for(started.wait(), 5)
        for i in (1, 2, 3):
            await _submit(connection, REF, f'queued-{i}', f'queued message {i}')
        queued = [r for r in authority.persistence.admissions.list(session_id='s') if r.status == 'queued']
        assert len(queued) == 3
        assert authority.persistence.admissions.get(admission_id=running['admission_id']).status == 'started'

        generation = authority._handle(REF).execution_generation
        handle = await authority.interrupt(connection.actor, REF, generation, cancel_queued=True)

        rows = {r.request_id: (r.status, r.outcome)
                for r in authority.persistence.admissions.list(session_id='s', pending_only=False)}
        assert rows['run-1'][0] in ('started', 'terminal')
        assert [rows[f'queued-{i}'] for i in (1, 2, 3)] == [('terminal', 'cancelled')] * 3
        stop.set()
        await asyncio.wait_for(authority.sessions['s'].task, 5)
        # The stopped turn did not hand off to a queued turn: only the first turn ever ran.
        assert executed == ['run-1']
        assert handle.execution_state in ('running', 'idle')
        assert authority._handle(REF).execution_state == 'idle'


@pytest.mark.asyncio
async def test_stop_from_the_ui_control_method_cancels_queued_admissions(tmp_path, monkeypatch):
    """The RPC Stop (session.interrupt) owns the queue too, not only the authority kwarg."""
    db, authority, connection, live = _authority(tmp_path, monkeypatch, busy_mode='queue')
    started, stop, executed, agents = asyncio.Event(), asyncio.Event(), [], []
    _install_turn(monkeypatch, authority, started, stop, executed, agents)
    seen = []
    real = authority.interrupt

    async def spy(actor, ref, generation, **kwargs):
        seen.append(kwargs)
        return await real(actor, ref, generation, **kwargs)
    monkeypatch.setattr(authority, 'interrupt', spy)

    with db:
        await _submit(connection, REF, 'run-1', 'first turn')
        await asyncio.wait_for(started.wait(), 5)
        for i in (1, 2, 3):
            await _submit(connection, REF, f'queued-{i}', f'queued message {i}')
        await connection.interrupt(REF, {'session_id': 's', 'execution_generation': authority._handle(REF).execution_generation})
        assert seen == [{'cancel_queued': True}]
        stop.set()
        await asyncio.wait_for(authority.sessions['s'].task, 5)
        assert executed == ['run-1']
        rows = {r.request_id: (r.status, r.outcome)
                for r in authority.persistence.admissions.list(session_id='s', pending_only=False)}
        assert [rows[f'queued-{i}'] for i in (1, 2, 3)] == [('terminal', 'cancelled')] * 3


@pytest.mark.asyncio
async def test_mid_turn_prompt_in_steer_mode_steers_instead_of_queueing(tmp_path, monkeypatch):
    db, authority, connection, live = _authority(tmp_path, monkeypatch, busy_mode='steer')
    started, stop, executed, agents = asyncio.Event(), asyncio.Event(), [], []
    _install_turn(monkeypatch, authority, started, stop, executed, agents)

    with db:
        await _submit(connection, REF, 'run-1', 'first turn')
        await asyncio.wait_for(started.wait(), 5)
        receipt = await _submit(connection, REF, 'steer-1', 'actually do X')
        assert receipt['admission_id']
        assert agents[0].steers == [('actually do X', receipt['admission_id'])]
        row = authority.persistence.admissions.get(admission_id=receipt['admission_id'])
        assert row.intent == 'steer'
        assert row.status == 'terminal' and row.outcome == 'steering'
        assert [r.request_id for r in authority.persistence.admissions.list(session_id='s') if r.status == 'queued'] == []
        stop.set()
        await asyncio.wait_for(authority.sessions['s'].task, 5)
        # The steered text joined the running turn; no new turn was started for it.
        assert executed == ['run-1']


@pytest.mark.asyncio
async def test_back_to_back_identical_queued_messages_merge_into_one_admission(tmp_path, monkeypatch):
    db, authority, connection, live = _authority(tmp_path, monkeypatch, busy_mode='queue')
    started, stop, executed, agents = asyncio.Event(), asyncio.Event(), [], []
    _install_turn(monkeypatch, authority, started, stop, executed, agents)

    with db:
        await _submit(connection, REF, 'run-1', 'first turn')
        await asyncio.wait_for(started.wait(), 5)
        ids = []
        for n in (1, 2, 3):
            ids.append((await _submit(connection, REF, f'repeat-{n}', 'no sorry, pixel 10 fold'))['admission_id'])
        rows = {r.request_id: r for r in authority.persistence.admissions.list(session_id='s', pending_only=False)}
        # The repeat replaces the queued tail in its own admit transaction: one queued turn runs,
        # and every request id is ledgered (a retry of an earlier one stays idempotent).
        assert [(r.request_id, r.payload['text'])
                for r in rows.values() if r.status == 'queued'] == [('repeat-3', 'no sorry, pixel 10 fold')]
        assert [(rows['repeat-1'].status, rows['repeat-1'].outcome)] == [('terminal', 'cancelled')]
        assert [(rows['repeat-2'].status, rows['repeat-2'].outcome)] == [('terminal', 'cancelled')]
        retry = await _submit(connection, REF, 'repeat-1', 'no sorry, pixel 10 fold')
        assert retry['admission_id'] == ids[0]
        assert len(authority.persistence.admissions.list(session_id='s', pending_only=False)) == 4
        stop.set()
        await asyncio.wait_for(authority.sessions['s'].task, 5)
        assert executed == ['run-1', 'repeat-3']


@pytest.mark.asyncio
async def test_stop_releases_the_cancelled_queued_admissions_media(tmp_path, monkeypatch):
    db, authority, connection, live = _authority(tmp_path, monkeypatch, busy_mode='queue')
    started, stop, executed, agents = asyncio.Event(), asyncio.Event(), [], []
    _install_turn(monkeypatch, authority, started, stop, executed, agents)
    released = []
    from gateway import session_ingress_media
    monkeypatch.setattr(session_ingress_media, 'release_admission_media',
                        lambda store, admission_id: released.append(admission_id))

    with db:
        await _submit(connection, REF, 'run-1', 'first turn')
        await asyncio.wait_for(started.wait(), 5)
        ids = []
        for i in (1, 2, 3):
            ids.append((await _submit(connection, REF, f'queued-{i}', f'queued message {i}'))['admission_id'])
        await authority.interrupt(connection.actor, REF, authority._handle(REF).execution_generation,
                                  cancel_queued=True)
        assert sorted(released) == sorted(ids)
        stop.set()
        await asyncio.wait_for(authority.sessions['s'].task, 5)


@pytest.mark.asyncio
async def test_cancelling_one_started_admission_does_not_cancel_the_queue(tmp_path, monkeypatch):
    """prompt.cancel stops one named admission; it is not a UI Stop and must leave the queue alone."""
    db, authority, connection, live = _authority(tmp_path, monkeypatch, busy_mode='queue')
    started, stop, executed, agents = asyncio.Event(), asyncio.Event(), [], []
    _install_turn(monkeypatch, authority, started, stop, executed, agents, interrupt_releases=False)

    with db:
        running = await _submit(connection, REF, 'run-1', 'first turn')
        await asyncio.wait_for(started.wait(), 5)
        await _submit(connection, REF, 'queued-1', 'queued message 1')
        await connection.cancel(REF, {'session_id': 's', 'admission_id': running['admission_id'],
                                      'execution_generation': authority._handle(REF).execution_generation})
        rows = {r.request_id: (r.status, r.outcome)
                for r in authority.persistence.admissions.list(session_id='s', pending_only=False)}
        assert rows['queued-1'] == ('queued', None)
        stop.set()
        await asyncio.wait_for(authority.sessions['s'].task, 5)
        assert executed == ['run-1', 'queued-1']


@pytest.mark.asyncio
async def test_identical_text_with_a_different_presentation_keeps_its_own_admission(tmp_path, monkeypatch):
    db, authority, connection, live = _authority(tmp_path, monkeypatch, busy_mode='queue')
    started, stop, executed, agents = asyncio.Event(), asyncio.Event(), [], []
    _install_turn(monkeypatch, authority, started, stop, executed, agents)

    with db:
        await _submit(connection, REF, 'run-1', 'first turn')
        await asyncio.wait_for(started.wait(), 5)
        plain = await _submit(connection, REF, 'repeat-1', 'same words')
        hidden = await connection.submit(REF, {'session_id': 's', 'text': 'same words',
                                               'submission_id': 'repeat-2', 'display_kind': 'hidden'})
        assert plain['admission_id'] != hidden['admission_id']
        queued = [r for r in authority.persistence.admissions.list(session_id='s') if r.status == 'queued']
        assert len(queued) == 2
        stop.set()
        await asyncio.wait_for(authority.sessions['s'].task, 5)


@pytest.mark.asyncio
async def test_replace_queued_in_steer_mode_keeps_the_replacement_queued(tmp_path, monkeypatch):
    """prompt.replace_queued's contract is an edited queued turn at the FIFO tail, not a steer."""
    from gateway.session_queued_controls import replace_queued
    from tests.gateway.test_prompt_queued_controls import interactive

    db, authority, connection, live = _authority(tmp_path, monkeypatch, busy_mode='steer')
    interactive(authority.persistence)
    started, stop, executed, agents = asyncio.Event(), asyncio.Event(), [], []
    _install_turn(monkeypatch, authority, started, stop, executed, agents)

    with db:
        await _submit(connection, REF, 'run-1', 'first turn')
        await asyncio.wait_for(started.wait(), 5)
        original, _created = authority.persistence.admissions.admit(
            epoch=authority.epoch, principal_id=connection.actor.subject, session_id='s',
            request_id='queued-1', payload={'text': 'draft'}, intent='queue')
        replacement = await replace_queued(connection, REF, {
            'session_id': 's', 'admission_id': original.admission_id,
            'submission_id': 'edit-1', 'text': 'edited draft'})
        row = authority.persistence.admissions.get(admission_id=replacement['admission_id'])
        assert (row.intent, row.status) == ('queue', 'queued')
        assert agents[0].steers == [], 'the replacement must not steer the live turn'
        stop.set()
        await asyncio.wait_for(authority.sessions['s'].task, 5)
        assert executed == ['run-1', 'edit-1']


def test_session_busy_mode_validates_a_session_override(tmp_path, monkeypatch):
    """Regression: the session's own override is validated against the fallback (old busy_config)."""
    from gateway.session_busy_controls import session_busy_mode

    db, authority, connection, live = _authority(tmp_path, monkeypatch, busy_mode='banana')
    with db:
        assert session_busy_mode(authority, REF) == 'interrupt'
        live.busy_input_mode = 'steer'
        assert session_busy_mode(authority, REF) == 'steer'


def _admit_automation_rows(authority, ref, *specs):
    """Queue automation admissions (completions, cron relays, ...) on the real ledger, as producers do."""
    route = authority.sessions[ref.session_id].route
    rows = []
    for request_id, text, descriptor in specs:
        row, _created = authority.persistence.admissions.admit(
            epoch=authority.epoch, principal_id='automation:' + route, session_id=ref.session_id,
            request_id=request_id, intent='queue',
            payload={'text': text, 'local_automation_v1': {
                'identity': request_id, 'owner': ref.session_id, 'route': route,
                'target': ref.session_id, **descriptor}})
        rows.append(row)
    return rows


def _completion_notes(authority, session_id, marker):
    from tests.fixtures.storage_read import transcript_rows
    return [row for row in transcript_rows(authority.persistence, session_id)
            if marker in str(row.get('content')) and (row.get('display_metadata') or {}).get('completion_note')]


def _install_note_aware_turn(monkeypatch, authority, started, stop, executed, agents):
    """A turn runner that first consults the real completion-note path, as execute_admission does."""
    from gateway import session_finite
    from gateway.session_completion_notes import note_if_unviewed

    async def execute(authority, ref, row):
        noted = await note_if_unviewed(authority, ref, row)
        if noted is not None:
            return noted
        agent = TurnAgent(stop)
        agents.append(agent)
        _wire_turn_agent(authority, row['generation'], agent)
        executed.append(row['request_id'])
        if len(executed) == 1:
            started.set()
        await asyncio.wait_for(stop.wait(), 5)
        return 'stopped' if agent.interrupted else 'done'
    monkeypatch.setattr(session_finite, 'execute_finite_admission', execute)


@pytest.mark.asyncio
async def test_stop_leaves_the_session_idle_and_holds_post_stop_automation_until_the_next_user_message(tmp_path, monkeypatch):
    """The UI Stop cancels every queued admission (the user's and the automation producers'), keeps
    the cancelled automation text for the user's next turn, and marks a later background-process
    completion as a note instead of starting a turn; the next user message releases the hold."""
    db, authority, connection, live = _authority(tmp_path, monkeypatch, busy_mode='queue')
    started, stop, executed, agents = asyncio.Event(), asyncio.Event(), [], []
    _install_note_aware_turn(monkeypatch, authority, started, stop, executed, agents)

    proc_id = '["completion","proc_e2e",1.0]'
    cron_id = '["cron","route","job-e2e"]'
    after_id = '["completion","proc_after",2.0]'
    with db:
        await _submit(connection, REF, 'run-1', 'first turn')
        await asyncio.wait_for(started.wait(), 5)
        for i in (1, 2):
            await _submit(connection, REF, f'queued-{i}', f'queued message {i}')
        _admit_automation_rows(authority, REF,
            (proc_id, '[IMPORTANT: Background process proc_e2e completed.] RESULT_PROC',
             {'display_kind': 'process_complete', 'display_text': 'Background Process Finished: proc_e2e'}),
            (cron_id, '[Cronjob "E2E" output — scheduled job, not the user.] RESULT_CRON', {}))
        queued = [r for r in authority.persistence.admissions.list(session_id='s') if r.status == 'queued']
        assert len(queued) == 4

        await connection.interrupt(REF, {'session_id': 's',
                                         'execution_generation': authority._handle(REF).execution_generation})
        rows = {r.request_id: (r.status, r.outcome)
                for r in authority.persistence.admissions.list(session_id='s', pending_only=False)}
        assert [rows[f'queued-{i}'] for i in (1, 2)] == [('terminal', 'cancelled')] * 2
        assert rows[proc_id] == ('terminal', 'cancelled') and rows[cron_id] == ('terminal', 'cancelled')
        assert live.stop_hold is True and len(live.stop_parked) == 2, live.stop_parked
        stop.set()
        await asyncio.wait_for(live.task, 5)
        assert executed == ['run-1']
        assert authority._handle(REF).execution_state == 'idle'

        # A background process finishing after the Stop must not wake the session.
        _admit_automation_rows(authority, REF,
            (after_id, '[IMPORTANT: Background process proc_after completed.] RESULT_AFTER',
             {'display_kind': 'process_complete', 'display_text': 'Background Process Finished: proc_after'}))
        authority._schedule_admitted(REF)
        row = None
        for _ in range(250):
            row = authority.persistence.admissions.find(principal_id='automation:route', session_id='s',
                                                         request_id=after_id)
            if row is not None and row.status == 'terminal':
                break
            await asyncio.sleep(0.02)
        assert row is not None and row.status == 'terminal', 'the held completion was noted, not left queued'
        if live.task is not None:
            await asyncio.wait_for(live.task, 5)
        assert executed == ['run-1'], 'no new turn started after the Stop'
        assert authority._handle(REF).execution_state == 'idle'
        assert len(_completion_notes(authority, 's', 'RESULT_AFTER')) == 1

        # The user's next message releases the hold and carries the parked texts as context notes.
        await _submit(connection, REF, 'after-stop', 'what did I miss?')
        for _ in range(250):
            if executed == ['run-1', 'after-stop']:
                break
            await asyncio.sleep(0.02)
        assert executed == ['run-1', 'after-stop']
        assert live.stop_hold is False and live.stop_parked == []
        assert len(_completion_notes(authority, 's', 'RESULT_PROC')) == 1
        assert len(_completion_notes(authority, 's', 'RESULT_CRON')) == 1
        assert len(_completion_notes(authority, 's', 'RESULT_AFTER')) == 1


@pytest.mark.asyncio
async def test_a_steered_message_after_stop_releases_the_hold(tmp_path, monkeypatch):
    """In steer mode the user's next message can join the still-running turn; the hold ends then
    too, so the next background completion is a turn again."""
    db, authority, connection, live = _authority(tmp_path, monkeypatch, busy_mode='steer')
    started, stop, executed, agents = asyncio.Event(), asyncio.Event(), [], []
    _install_turn(monkeypatch, authority, started, stop, executed, agents, interrupt_releases=False)

    with db:
        await _submit(connection, REF, 'run-1', 'first turn')
        await asyncio.wait_for(started.wait(), 5)
        await authority.interrupt(connection.actor, REF, authority._handle(REF).execution_generation,
                                  cancel_queued=True)
        assert live.stop_hold is True
        receipt = await _submit(connection, REF, 'steer-after-stop', 'actually do X')
        row = authority.persistence.admissions.get(admission_id=receipt['admission_id'])
        assert row.outcome == 'steering'
        assert live.stop_hold is False
        assert agents[0].steers == [('actually do X', receipt['admission_id'])]
        stop.set()
        await asyncio.wait_for(authority.sessions['s'].task, 5)


@pytest.mark.asyncio
async def test_a_failed_queue_listing_does_not_latch_the_stop_hold(tmp_path, monkeypatch):
    """A Stop whose queue read fails must degrade to the pre-Stop behaviour, not park the session."""
    db, authority, connection, live = _authority(tmp_path, monkeypatch, busy_mode='queue')
    started, stop, executed, agents = asyncio.Event(), asyncio.Event(), [], []
    _install_turn(monkeypatch, authority, started, stop, executed, agents)

    with db:
        await _submit(connection, REF, 'run-1', 'first turn')
        await asyncio.wait_for(started.wait(), 5)
        real_list = authority.persistence.admissions.list

        def failing_list(*args, **kwargs):
            raise RuntimeError('disk busy')

        monkeypatch.setattr(authority.persistence.admissions, 'list', failing_list)
        await authority._cancel_queued_for_stop(REF, connection.actor)
        assert live.stop_hold is False and live.stop_parked == []
        monkeypatch.setattr(authority.persistence.admissions, 'list', real_list)
        stop.set()
        await asyncio.wait_for(live.task, 5)
        assert executed == ['run-1']
