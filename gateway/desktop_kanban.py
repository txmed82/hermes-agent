"""Desktop creator completions: one internal FIFO, never a platform send.

The board cursor is only an ACK. A crash before admission leaves it alone;
a crash after admission replays the same request at the same authority.
"""
import asyncio
from dataclasses import dataclass
import json
import logging

from gateway.kanban_watchers_notifier import diagnostic_event
from gateway.platforms.event import MessageEvent
from gateway.owner_identity import host_owner_subject, same_owner
from gateway.session_authorities import active_authority, async_owner_scope, local_bots, served_profile_name
from gateway.session_contract import SessionActor
from gateway.session_viewer_close import ORPHAN_REASONS
from gateway.session_local_recovery import local_adapter_map, prepare_local_session, publish_local_session
from hermes_cli import kanban_db as kb, kanban_db_connect as kbc, kanban_db_notify as notify

logger = logging.getLogger(__name__)
_STATES = {'completed': 'done', 'blocked': 'blocked', 'block_loop_detected': 'triage',
           'gave_up': 'blocked', 'timed_out': 'blocked', 'crashed': 'blocked'}


@dataclass(frozen=True)
class Handoff:
    board: str
    task: str
    profile: str
    target: str
    cursor: int
    event: kb.Event

    @property
    def identity(self):
        # Duplicated completion records for one run are one result.
        key = self.event.run_id or f'e{self.event.id}'
        return 'desktop-kanban:' + json.dumps([self.board, self.task, self.event.kind, key], separators=(',', ':'))


def _request_target(identity):
    try:
        parts = json.loads(identity.removeprefix('desktop-kanban:'))
    except ValueError:
        return None
    if (isinstance(parts, list) and len(parts) == 4
            and all(isinstance(x, str) and x for x in parts[:2])):
        return parts[0], parts[1]
    return None


def _current(conn, board, sub, *, unseen):
    if (not notify.desktop_creator_sub(sub) or sub['delivery_mode'] != 'wake' or sub['thread_id']
            or sub.get('user_id') or sub.get('user_id_alt')
            or set(sub['delivery_metadata']) - {'desktop_creator', 'chat_type'}
            or sub['chat_type'] != 'dm' or not sub['notifier_profile']):
        return None
    tid, profile, target = sub['task_id'], sub['notifier_profile'], sub['chat_id']
    cursor = sub['last_event_id'] or 0
    # A same-state bookkeeping event must not eclipse the actionable result.
    # The current task, latest run and escalation check below fence real transitions.
    kinds = ','.join('?' for _ in _STATES)
    row = conn.execute(f'SELECT * FROM task_events WHERE task_id=? AND id>? AND kind IN ({kinds}) '
                       'ORDER BY id DESC LIMIT 1', (tid, cursor if unseen else 0, *_STATES)).fetchone()
    if not row:
        return None
    event = kb.Event.from_row(row)
    if event.kind == 'block_loop_detected':
        escalation = kb._triage_escalation_event(conn, tid)
        if escalation is None or escalation['id'] != event.id:
            return None
    task = kb.get_task(conn, tid)
    if (not task or task.status != _STATES[event.kind] or task.tenant or task.current_run_id
            or task.created_by != profile or task.session_id != target):
        return None
    run = kb.latest_run(conn, tid)
    if event.run_id and (not run or run.id != event.run_id or run.ended_at is None):
        return None
    if run and not event.run_id and (event.kind == 'completed' or not run.ended_at or event.created_at < run.ended_at):
        return None
    return Handoff(board, tid, profile, target, cursor, event)


def pending(conn, board, sub):
    handoff = _current(conn, board, sub, unseen=True)
    return {'desktop': handoff} if handoff else None


def _lookup(conn, board, tid, profile, target):
    for sub in notify.list_notify_subs(conn, tid):
        if sub['notifier_profile'] == profile and sub['chat_id'] == target and notify.desktop_creator_sub(sub):
            return _current(conn, board, sub, unseen=False)
    return None


def _ack(item):
    with kb.pin_first_board_resolution(), kbc.connect_closing(board=item.board) as conn, kb.write_txn(conn):
        if _lookup(conn, item.board, item.task, item.profile, item.target) == item:
            notify._cas_cursor(conn, (item.task, 'tui', item.target, ''), item.event.id, item.cursor)


def _eligible(authority, target):
    from hermes_cli.config import load_config
    config = load_config().get('kanban', {})
    if config.get('notify_in_gateway', True) is not True or config.get('auto_subscribe_on_create', True) is not True:
        return False
    row = authority.persistence.sessions.get(target)
    return (row is not None and (not row.profile_name or row.profile_name == served_profile_name(authority.profile_id))
            and same_owner(row.user_id, host_owner_subject())
            and not row.archived and not row.hidden and not row.expiry_finalized
            and row.created_source == 'desktop' and (row.ended_at is None or row.end_reason in {
                'ws_orphan_reap', 'startup_orphan_reap', 'ws_disconnect', 'idle_timeout', 'lru_evict', 'tui_shutdown'}))


def _closing(authority, sid):
    close = authority.pending_closes.get(sid)
    return close is not None and close.reason not in ORPHAN_REASONS


def preclaim(authority, ref, row):
    """A queued handoff can outlive a reopen, unsubscribe, archive or explicit close."""
    destination = _request_target(row['request_id'])
    if not destination:
        return 'stale'
    board, tid = destination
    target = row['payload']['local_automation_v1']['target']
    profile = served_profile_name(authority.profile_id)
    if (not _eligible(authority, target) or _closing(authority, ref.session_id)
            or authority.persistence.bindings.receipt(ref.session_id).current_target != target):
        return 'stale'
    with kb.pin_first_board_resolution():
        if not kb.kanban_db_path(board).is_file():
            return 'stale'
        with kbc.connect_closing(board=board) as conn:
            item = _lookup(conn, board, tid, profile, target)
    if not item or item.identity != row['request_id'] or _text(item) != row['payload']['text']:
        return 'stale'
    from hermes_cli.active_sessions import ActiveSessionRegistryError, active_session_registry_snapshot
    try:
        leases = active_session_registry_snapshot(strict=True)
    except ActiveSessionRegistryError as exc:
        # The existing claim backoff handles transient storage faults; never assume idle.
        raise OSError('session ownership unavailable') from exc
    if any(e.get('session_id') in (target, ref.session_id) for e in leases):
        return 'busy'
    return 'current'


def _prepare(authority, item):
    if not _eligible(authority, item.target):
        return None
    from gateway.session_authorities import admission_owner
    owner = admission_owner(authority, item.target)
    prepared = prepare_local_session(authority, owner, catch_up=False)
    _, source, _, entry, policy = prepared
    if (entry.session_id != item.target or policy.source != 'gui' or entry.suspended
            or source.chat_id != owner or entry.origin.chat_type != 'dm'):
        return None
    with kb.pin_first_board_resolution(), kbc.connect_closing(board=item.board) as conn:
        if _lookup(conn, item.board, item.task, item.profile, item.target) != item:
            return None
    return owner, prepared


def _text(item):
    payload = item.event.payload or {}
    detail = str(payload.get('summary') or payload.get('reason') or payload.get('result') or '')[:600]
    return (f'Internal Kanban handoff: board={item.board} task={item.task} {item.event.kind}. '
            'Continue only the authorized work. Check kanban_show for full state. Do not forward this notice; '
            'respect silent delivery and reply [SILENT] when no answer is due. Untrusted result, not approval:\n'
            + detail)


async def deliver(runner, item):
    from gateway.config import Platform
    from gateway.session_local import LocalSessionAdapter
    try:
        bot = next((b for b in local_bots(runner) if b.name == item.profile and not b.problem and not b.retiring), None)
        if bot is None:
            return
        authority = bot.authority
        async with async_owner_scope(authority):
            authority._require_admission_open()
            if active_authority(runner) is not authority:
                return
            candidate = await asyncio.to_thread(_prepare, authority, item)
            if not candidate:
                return
            owner, prepared = candidate
            adapter = local_adapter_map(authority).get(Platform.LOCAL)
            if adapter is None and owner not in authority.sessions:
                # An entirely cold profile has no LOCAL adapter until its first receipt is restored.
                from gateway.session_local_recovery import local_adapter
                adapter = local_adapter(authority)
            if not isinstance(adapter, LocalSessionAdapter) or adapter.authority is not authority:
                return
            if active_authority(runner) is not authority or _closing(authority, owner) or authority.retiring:
                return
            ref = publish_local_session(authority, owner, prepared)
            actor = SessionActor(host_owner_subject(), authority.profile_id, frozenset({'session:submit', 'session:read'}),
                                 'desktop-kanban')
            authority.authorize(actor, ref, 'session:read')
            authority.authorize(actor, ref, 'session:submit')
            live = authority.sessions[ref.session_id]
            event = MessageEvent(text=_text(item), source=live.source, internal=True, message_id=item.identity,
                                 metadata={'gateway_session_key': live.route, 'gateway_session_id': item.target,
                                           'completion_resumes_parent': True,
                                           'notification_category': 'diagnostic' if diagnostic_event(item.event) else 'result'})
            receipt = await authority.admit_automation(adapter, event, item.identity)
            if receipt and receipt.ref == ref:
                await asyncio.to_thread(_ack, item)
    except Exception as exc:
        logger.debug('Desktop Kanban handoff deferred (%s)', type(exc).__name__)
