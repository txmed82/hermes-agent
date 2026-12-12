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
import signal
import threading

import pytest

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


@pytest.mark.platforms("posix")
def test_interrupting_the_wait_cancels_the_worker_instead_of_leaving_it_running():
    """Ctrl-C while the caller waits must stop the worker's loop (any admitted fire is left to
    receipt reconciliation, exactly like the in-thread ``asyncio.run`` it replaces), not leave a
    non-daemon thread observing the run that the interpreter then waits on at exit."""
    started, cancelled = threading.Event(), threading.Event()

    async def observe_forever():
        started.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    def interrupt_once_started():
        if not started.wait(10):
            return  # never interrupt a later test; the caller's own assertion reports the stall
        # A real signal at the main thread wakes its blocked wait (interrupt_main() does not).
        signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)

    async def agent_turn():
        threading.Thread(target=interrupt_once_started, daemon=True).start()
        scheduler_authority._run_sync(observe_forever)

    # A bare loop (no asyncio.run SIGINT handler) so the interrupt lands in the caller's wait.
    assert threading.current_thread() is threading.main_thread()
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
    loop = asyncio.new_event_loop()
    try:
        try:
            loop.run_until_complete(agent_turn())
        except KeyboardInterrupt:
            pass
        else:
            raise AssertionError('the interrupt never reached the waiting caller')
    finally:
        loop.close()
    assert cancelled.wait(5), 'the worker kept observing after the caller was interrupted'
    for worker in [t for t in threading.enumerate() if t.name.startswith('cron-sync')]:
        worker.join(5)
        assert not worker.is_alive(), 'the worker thread outlived the interrupted wait'


@pytest.mark.platforms("posix")
def test_one_ctrl_c_under_asyncio_run_cancels_the_worker():
    """``hermes chat -q`` runs its turn under ``asyncio.run``, whose SIGINT handler only queues a
    cancel on the first Ctrl-C; the caller blocked in the wait could never run it. One Ctrl-C must
    still cancel the worker, then reach asyncio's own handler (the turn ends as a normal cancel)."""
    started, cancelled = threading.Event(), threading.Event()

    async def observe_forever():
        started.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    def interrupt_once_started():
        if started.wait(10):
            signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)

    async def agent_turn():
        threading.Thread(target=interrupt_once_started, daemon=True).start()
        scheduler_authority._run_sync(observe_forever)

    assert threading.current_thread() is threading.main_thread()
    before = signal.getsignal(signal.SIGINT)
    try:
        asyncio.run(agent_turn())
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    else:
        raise AssertionError('the run-now wait ignored the interrupt')
    assert cancelled.wait(5), 'one Ctrl-C under asyncio.run left the worker observing'
    for worker in [t for t in threading.enumerate() if t.name.startswith('cron-sync')]:
        worker.join(5)
        assert not worker.is_alive(), 'the worker thread outlived the interrupted wait'
    assert signal.getsignal(signal.SIGINT) is before


def test_sync_caller_failure_is_not_chained_to_the_loop_probe():
    """With no running loop the coroutine's own error surfaces without the probe's RuntimeError."""
    async def boom():
        raise ValueError('transport failed')

    try:
        scheduler_authority._run_sync(boom)
    except ValueError as exc:
        assert exc.__context__ is None
    else:
        raise AssertionError('expected the coroutine error')


def test_interrupt_right_after_queueing_the_worker_keeps_it_from_running(monkeypatch):
    """An interrupt between queueing the worker and waiting on it must still abandon the worker."""
    import concurrent.futures
    ran, queued = threading.Event(), []
    release = threading.Event()
    real_pool = concurrent.futures.ThreadPoolExecutor

    class InterruptedAfterSubmit(real_pool):
        def submit(self, fn, *args, **kwargs):
            def held():
                release.wait(5)  # the worker starts only after the interrupt has been handled
                return fn(*args, **kwargs)
            queued.append(super().submit(held))
            raise KeyboardInterrupt

    monkeypatch.setattr(concurrent.futures, 'ThreadPoolExecutor', InterruptedAfterSubmit)

    async def coroutine():
        ran.set()

    async def agent_turn():
        scheduler_authority._run_sync(coroutine)

    try:
        asyncio.run(agent_turn())
    except KeyboardInterrupt:
        pass
    else:
        raise AssertionError('expected the interrupt')
    release.set()
    assert len(queued) == 1
    concurrent.futures.wait(queued, timeout=5)
    assert queued[0].done() and not ran.is_set()
