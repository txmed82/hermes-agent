"""Passive delivery of an opted-in scheduled final to its own existing Bot Chat."""
import asyncio
import json
from functools import partial

from gateway.session_persistence import authority_persistence
from persistence.core.errors import AuthorityRefusal


def _final(authority, job_id, key):
    """Only the terminal scheduler receipt can supply text, never a wake or transport."""
    from agent.runtime_scope import bind_profile_scope
    from cron import scheduler
    from cron.executions import get_execution
    from cron.scheduler import _is_cron_silence_response
    from cron.scheduler_delivery import _redact_cron_payload
    from persistence.authority.bindings import cron_request_id, local_session_id
    from persistence.authority.vocabulary import CRON_PRINCIPAL_ID

    # A queued automation may resume on a different owner process after a restart.
    with bind_profile_scope(authority_persistence(authority).scope.profile_dir, hydrate_secrets=False):
        reports = (scheduler.load_config_readonly().get('cron') or {}).get('bot_chat_reports')
        if not isinstance(reports, list) or job_id not in reports:
            raise AuthorityRefusal('permission_denied')
        fire = get_execution(key)
    if (not fire or fire['job_id'] != job_id or fire['source'] != 'builtin' or not fire['scheduled_instant']
            or fire['status'] not in ('running', 'completed')):
        raise AuthorityRefusal('permission_denied')
    request = cron_request_id(job_id, key)
    sid = local_session_id(authority.profile_id, CRON_PRINCIPAL_ID, request)
    admissions = authority_persistence(authority).admissions
    origin = admissions.find(principal_id=CRON_PRINCIPAL_ID, session_id=sid, request_id=request)
    if not origin or origin.status != 'terminal' or origin.outcome != 'completed':
        raise AuthorityRefusal('not_found')
    saved = admissions.settled_result(admission_id=origin.admission_id)
    result = saved.result['result']['cron_result'] if saved and saved.result else None
    if not result or result[0] is not True or result[3] or not isinstance(result[2], str):
        raise AuthorityRefusal('invalid_params')
    text = _redact_cron_payload(result[2], 'scheduled report').strip()
    if not text or _is_cron_silence_response(text) or text == '[REDACTED - redaction failed]':
        raise AuthorityRefusal('invalid_params')
    return text


def _target(authority):
    from gateway.config import Platform
    from gateway.owner_identity import host_owner_subject
    from gateway.session_contract import SessionActor
    from gateway.session_local_recovery import restore_local_session

    store = authority_persistence(authority)
    actor = SessionActor(host_owner_subject(), authority.profile_id, frozenset({'session:submit', 'session:read'}),
                         'cron-report')
    bot = store.sessions.get_by_title('Bot Chat')
    chat_id = (bot.chat_id or bot.session_id) if bot else None
    if not bot or not chat_id or not store.bindings.binding_marks(chat_id).policy:
        raise AuthorityRefusal('not_found')
    ref = restore_local_session(authority, chat_id)
    authority.authorize(actor, ref, 'session:submit')
    authority.authorize(actor, ref, 'session:read')
    live = authority.sessions[ref.session_id]
    if live.source.platform != Platform.LOCAL or authority.physical_target(ref) != store.lineage.tip(bot.session_id):
        raise AuthorityRefusal('admission_conflict')
    return ref, live


async def write_report(authority, ref, row):
    """At the FIFO head: revalidate after waiting or restart, and archive outside model context."""
    from gateway.session_runtime_workers import tracked_write
    from persistence.conversation.messages import TranscriptRead
    from persistence.core.conventions import RowVisibility

    _, _, (job_id, key) = json.loads(row['request_id'])
    text = await asyncio.to_thread(_final, authority, job_id, key)
    if _target(authority)[0] != ref:
        raise AuthorityRefusal('admission_conflict')
    target = authority.physical_target(ref)
    messages = authority_persistence(authority).messages
    metadata = {'job_id': job_id, 'execution_id': key}
    note = 'Scheduled report\n\n' + text
    mid = await tracked_write(authority, partial(messages.append_completion_note, target, row['admission_id'],
                                                 note, 'cron_report', metadata))
    rows = await asyncio.to_thread(messages.read_transcript, target,
                                   TranscriptRead(after_id=mid - 1, limit=1, include_reports=True))
    if (not rows or rows[0].id != mid or rows[0].role != 'system' or rows[0].content != note
            or rows[0].visibility != RowVisibility.COMPACTION_ARCHIVED or rows[0].display_kind != 'cron_report'
            or (rows[0].display_metadata or {}).get('execution_id') != key):
        raise AuthorityRefusal('storage_unavailable')
    authority.pending_results[row['admission_id']] = {'result': {'report_row': mid, 'messages': []}, 'usage': {}}


async def _deliver(authority, job_id, key, content):
    from gateway.session_authorities import async_owner_scope
    from gateway.session_automation import admit_route_wake, route_wake_identity
    from gateway.session_local_recovery import local_adapter

    async with async_owner_scope(authority):
        if await asyncio.to_thread(_final, authority, job_id, key) != content.strip():
            raise AuthorityRefusal('admission_conflict')
        ref, live = _target(authority)
        runner = authority.runner
        request = [job_id, key]
        identity = route_wake_identity(runner, live.source, 'cron-report', request)
        if not await admit_route_wake(runner, local_adapter(authority), live.source, 'Scheduled report',
                                      'cron-report', request_id=request):
            raise AuthorityRefusal('not_found')
        admissions = authority_persistence(authority).admissions
        row = await asyncio.to_thread(admissions.find, principal_id='automation:' + live.route,
                                      session_id=ref.session_id, request_id=identity)
        if not row:
            raise AuthorityRefusal('not_found')
        if row.status != 'terminal':
            waiter = authority.waiters.setdefault(row.admission_id, asyncio.get_running_loop().create_future())
            # Settlement can race the lookup above. Register first, then check again.
            try:
                if (await asyncio.to_thread(admissions.get, admission_id=row.admission_id)).status != 'terminal':
                    await asyncio.wait_for(asyncio.shield(waiter), 45)
            finally:
                if authority.waiters.get(row.admission_id) is waiter:
                    authority.waiters.pop(row.admission_id)
        saved = await asyncio.to_thread(admissions.settled_result, admission_id=row.admission_id)
        if (not saved or saved.record.outcome != 'completed' or not saved.result
                or not saved.result['result'].get('report_row')):
            raise AuthorityRefusal('storage_unavailable')


def deliver_report(job, content, profile):
    from cron.delivery_queue import get_status
    from cron.scheduler_delivery import _redact_cron_payload
    from gateway.session_cron import owner_for_home
    from hermes_cli.profiles import get_profile_dir
    from hermes_constants import get_hermes_home

    try:
        home = get_hermes_home().resolve()
        owner = owner_for_home(home)
        key = job['execution_id']
        delivery = get_status(key)
        if (not owner or (profile and get_profile_dir(profile).resolve() != home)
                or not delivery or delivery['status'] != 'delivering' or delivery['for_failure']
                or delivery['content'] != content or json.loads(delivery['job_json'])['id'] != job['id']):
            raise AuthorityRefusal('permission_denied')
        authority, loop = owner
        redacted = _redact_cron_payload(content, 'scheduled report')
        future = asyncio.run_coroutine_threadsafe(_deliver(authority, job['id'], key, redacted), loop)
        try:
            future.result(60)
        except TimeoutError:
            future.cancel()  # stop observing; a committed FIFO note still belongs to the owner
            raise
    except Exception as exc:  # health: allow BLE001 -- never leak transport exception text or report content to the job ledger
        return f'Bot Chat report not confirmed ({type(exc).__name__})'
    return None