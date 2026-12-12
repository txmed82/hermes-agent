"""Run-now and receipt recovery from a caller that already runs an event loop.

An agent turn outside the gateway (a kanban worker, ``hermes chat -q``) calls the synchronous cron
API from inside its own loop. ``asyncio.run`` refuses to nest there, and the refusal used to be
booked as a failed cron run ("RuntimeError: asyncio.run() cannot be called from a running event
loop") that notified the operator. The transport must run instead.
"""
import asyncio
from contextlib import asynccontextmanager
import contextvars
import json
import threading

from cron import executions, jobs, scheduler, scheduler_authority
from hermes_cli import gateway_client

_marker: contextvars.ContextVar[str | None] = contextvars.ContextVar('cron_loop_test_marker', default=None)


def _peer(monkeypatch, answer, seen):
    class Peer:
        async def rpc(self, method, **params):
            seen.append((method, threading.get_ident(), _marker.get()))
            return answer(method)

    @asynccontextmanager
    async def connected():
        yield Peer()
    monkeypatch.setattr(gateway_client, 'connect_gateway', connected)


def _terminal(method):
    if method == 'cron.submit':
        return {'session_id': 'cron-fire', 'admission_id': 'admit'}
    return {'status': 'terminal', 'result': [True, 'document', 'answer', None]}


def test_run_job_inside_a_running_loop_executes_instead_of_raising(monkeypatch):
    seen = []
    _peer(monkeypatch, _terminal, seen)

    async def agent_turn():
        _marker.set('caller-context')
        return threading.get_ident(), scheduler.run_job({'id': 'job'}, execution_id='fire')

    caller, result = asyncio.run(agent_turn())
    assert result == (True, 'document', 'answer', None)
    assert [method for method, _, _ in seen] == ['cron.submit', 'cron.status']
    # The transport ran on its own loop off the caller's thread, with the caller's context.
    assert all(tid != caller for _, tid, _ in seen)
    assert all(marker == 'caller-context' for _, _, marker in seen)


def test_run_job_without_a_running_loop_is_unchanged(monkeypatch):
    seen = []
    _peer(monkeypatch, _terminal, seen)
    token = _marker.set('plain-sync')
    try:
        result = scheduler.run_job({'id': 'job'}, execution_id='fire-sync')
    finally:
        _marker.reset(token)
    assert result == (True, 'document', 'answer', None)
    assert all(tid == threading.get_ident() for _, tid, _ in seen)
    assert all(marker == 'plain-sync' for _, _, marker in seen)


def test_owner_error_inside_a_running_loop_keeps_its_semantics(monkeypatch):
    """A failure raised by the transport itself is still booked as that failure, not swallowed."""
    @asynccontextmanager
    async def unavailable():
        raise gateway_client.GatewayClientError('owner_unavailable')
        yield
    monkeypatch.setattr(gateway_client, 'connect_gateway', unavailable)

    async def agent_turn():
        return scheduler.run_job({'id': 'job'}, execution_id='fire-err')

    result = asyncio.run(agent_turn())
    assert result[0] is False and 'owner_unavailable' in str(result[3])
    assert 'running event loop' not in str(result[3])


def test_reconcile_pending_inside_a_running_loop_observes_the_receipt(tmp_path, monkeypatch):
    seen = []
    _peer(monkeypatch, lambda method: {'status': 'missing', 'result': None}, seen)
    with jobs.use_cron_store(tmp_path / 'cron'):
        job = jobs.create_job(prompt='report', schedule='every 1h', deliver='local')
        fire = executions.create_execution(job['id'], source='test')['id']
        executions.mark_execution_running(fire)
        with executions._transaction() as conn:
            conn.execute('UPDATE executions SET process_id=?,pid=? WHERE id=?', ('old-owner', 999999, fire))
        journal = scheduler_authority.journal_path(job['id'], fire)
        journal.parent.mkdir(parents=True, exist_ok=True)
        journal.write_text(json.dumps({'params': {'job_id': job['id'], 'request_id': fire,
                                                  'extra_prompt': None}, 'receipt': None}))

        async def agent_turn():
            scheduler_authority.reconcile_pending()

        asyncio.run(agent_turn())
        assert [method for method, _, _ in seen] == ['cron.recover']
        assert (executions.get_execution(fire) or {}).get('status') == 'failed'
        assert not journal.exists()
