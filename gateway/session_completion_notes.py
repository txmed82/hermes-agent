"""A completion for a local session no viewer is watching is written into it as a note (#134889 LC-7).

Main's CLI and TUI hosted async delegations and background processes in their own process, so once
the user left nothing started a turn for them. Under the gateway the owner outlives its viewers. The
completion is admitted like any producer input. Producers still coalesce a batch into one admission
under its primary identity, the siblings' identities in its descriptor: a lookup by any of them finds
it (``completion_admission``), results already admitted are left out of a new batch, and the one
outcome, note or turn, covers the whole batch. When that admission comes up for execution with no
viewer attached (the authority's own subscriber records) the executor records it in the session's
history, where the next turn sees it, and settles the admission without a model call. Queue order, restart survival and
exactly-once are the admission contract's. With a viewer attached it runs as the turn it always was,
except a local cron result, which is always a note; messaging, ``/loop``, goal and heartbeat wakes never
reach here. A local Kanban wake is a resume (below): a finished card the session subscribed to.

A background process that a mid-turn user message moved off the foreground (``preempted``: the
steer preemption yields a running terminal command to the background) is a note whether or not a
viewer watches. The turn that answered that message already replied; its exit starting a turn of its
own read to the user as the agent "starting to think again" after it said it was done. The process
keeps running (killing it would lose work the user did not ask to stop) and the agent can still wait
on it in the same turn; once that turn ends, the result waits for the user's next message.

A result the parent carries on from (``resumes_parent``: an async delegation's final result, a
background process's exit) runs as a turn with no viewer too. A viewer going away is not the user
ending the work: a laptop asleep, a dropped socket or a closed browser tab leaves the session's plan
mid-flight, and the parent dispatched that work to carry on when it finished. Only a chat the user
closed (exit, /new, a resume or branch switch, or a deliberate archive, which also parks the viewers
attached to it: ``session_viewer_close.park_viewers``) keeps its results as notes, and
a finished Kanban card is a note only in a chat the user archived: a board keeps its pipeline moving
through the chat that subscribed to it after exit or /new, as it always did. An async delegation whose
final result has a failed child (``wakes_parent``) is a resume too, bounded: at most
``UNATTENDED_WAKE_LIMIT`` failed-result wakes in a row while nobody watches. Only failed delegations
spend that limit: successful results and process exits, whatever their exit code, are not counted.
"""
import json
import logging
from functools import partial

from gateway.session_unattended_unknown import is_unattended

logger = logging.getLogger(__name__)

# ``_completion_delivery_identity`` kinds: an async delegation's result, a background process's exit
# and its watch-pattern notices.
_NOTED_PRODUCERS = frozenset({'async_delegation', 'completion', 'watch_match', 'watch_disabled'})
# A cron result for a local chat (``session_cron.deliver_to_local_chat``) is finished text: a note
# with or without a viewer, since a turn over it would only spend a model call (#143547 CRON-11).
# A plugin card (``gateway/plugin_cards.py``) is never a turn either, on a local or a messaging route.
_ALWAYS_NOTED = frozenset({'cron', 'plugin-card', 'cron-report'})
_NATIVE_NOTED = frozenset({'plugin-card'})
# A finished card a local chat subscribed to (``gateway/wake.py``) is a turn with or without a viewer,
# except in a chat the user archived (``_archived_by_user``). Exit, /new and a TUI close do not stop it.
_RESUMING_PRODUCERS = frozenset({'kanban-wake'})
# Failed-delegation wakes one session may run in a row with nobody watching. A woken parent that
# re-dispatches into the same failure (billing, a usage limit) would otherwise wake itself forever; past
# the limit the failure is a note again until a viewer attaches or the user sends something.
UNATTENDED_WAKE_LIMIT = 3


def _producer(identity):
    try:
        return json.loads(identity)[0]
    except (ValueError, TypeError, IndexError, KeyError):
        return None


def _noted_descriptor(row):
    payload = (row or {}).get('payload', {})
    local = payload.get('local_automation_v1')
    if local is not None:
        return local if _producer(local['identity']) in _NOTED_PRODUCERS | _ALWAYS_NOTED | _RESUMING_PRODUCERS else None
    native = (payload.get('native_text_v1') or {}).get('automation')
    return native if native is not None and _producer(native['identity']) in _NATIVE_NOTED else None


def _row_text(payload):
    text = payload.get('text')
    if text is None:
        text = (payload.get('native_text_v1') or {}).get('event', {}).get('text')
    return text if isinstance(text, str) else ''


def _row_descriptor(row):
    payload = (row or {}).get('payload') or {}
    descriptor = payload.get('local_automation_v1') or (payload.get('native_text_v1') or {}).get('automation')
    return dict(descriptor) if isinstance(descriptor, dict) else None


def stop_held(live, row):
    """A user Stop parked this session (``LiveSession.stop_hold``) and *row* is automation: it must
    be written as a note, never started as a turn, until the user's next message reaches the FIFO."""
    return bool(live is not None and getattr(live, 'stop_hold', False)
                and is_unattended({'principal_id': (row or {}).get('principal_id'),
                                   'payload': (row or {}).get('payload') or {}}))


def noted_completion(row, live=None):
    """*row* is a local completion admission (or a plugin card): a note when it runs with no viewer
    attached (unless it wakes its parent, which ``note_if_unviewed`` decides when it runs), and any
    automation row a user Stop is holding."""
    return _noted_descriptor(row) is not None or stop_held(live, row)
def reopens_at_claim(authority, ref, row):
    """Whether *row*'s claim reopens the finalized conversation it lands in, under the claim's storage retry.
    A note leaves it closed, and most completions decide note or turn only when they run
    (``note_if_unviewed``). A Kanban wake is a turn unless the user archived the chat, so it reopens here:
    after the claim, one locked write would end the card's only wake as failed."""
    descriptor = _noted_descriptor(row)
    if descriptor is None:
        return True
    if _producer(descriptor['identity']) not in _RESUMING_PRODUCERS:
        return False
    from gateway.session_viewer_close import watched
    live = authority.sessions.get(ref.session_id)
    return (live is not None and watched(live)) or not _archived_by_user(_session_row(authority, ref.session_id))


def _closed_by_user(authority, session_id):
    """The user ended this chat's work: exit or /new refused its dispatches (``refuse_for_session``,
    held in memory), its close is still pending in ``pending_closes`` (re-armed from the store after a
    restart, while its FIFO is busy), or its row ended for a reason recovery does not resume (which
    outlives a restart). An orphan reap (the last viewer vanished) and an agent close are not the user's.
    A wake in a closed chat would also run its re-dispatched child inside the wake turn, refused the
    background."""
    from agent.subagents.background import refused_for_session
    from gateway.session_viewer_close import ORPHAN_REASONS
    # A close still pending (its FIFO was busy) outlives a restart in ``pending_closes``; the refusal does not.
    pending = authority.pending_closes.get(session_id)
    if refused_for_session((authority.profile_id, session_id)) or (
            pending is not None and pending.reason not in ORPHAN_REASONS):
        return True
    from persistence.conversation.sessions import RECOVERABLE_END_REASONS
    row = _session_row(authority, session_id)
    return row is not None and ((bool(row.ended_at) and row.end_reason not in RECOVERABLE_END_REASONS)
                                or _archived_by_user(row))


def _session_row(authority, session_id):
    from gateway.session_persistence import authority_persistence
    from gateway.session_viewer_close import _physical_target
    return authority_persistence(authority).sessions.get(_physical_target(authority, session_id))


def _archived_by_user(row):
    """A deliberate archive, not the idle sweep's ``auto_archived`` (#173667)."""
    return row is not None and bool(row.archived) and not row.auto_archived


def _wakes_unviewed_parent(authority, session_id, live, descriptor):
    """A result the parent carries on from (``resumes_parent``) or a failed async delegation
    (``wakes_parent``) with no viewer attached: the parent dispatched that work and is waiting on it,
    so it runs as the parent's turn instead of stalling until a human returns. Not in a chat the user
    closed (``_closed_by_user``), or for a local Kanban wake, archived; a failed delegation not past
    ``UNATTENDED_WAKE_LIMIT`` (a process exit is a resume whatever its exit code)."""
    failed = descriptor.get('wakes_parent')
    kanban = _producer(descriptor['identity']) in _RESUMING_PRODUCERS
    if not (failed or kanban or descriptor.get('resumes_parent')):
        return False
    if _archived_by_user(_session_row(authority, session_id)) if kanban else _closed_by_user(authority, session_id):
        return False
    if not failed:
        return True
    if live.unattended_wakes >= UNATTENDED_WAKE_LIMIT:
        return False
    live.unattended_wakes += 1
    return True


async def reopen_for_turn(authority, ref):
    """A turn (never a note) makes *ref*'s finalized row live again: a local session's receipt tip, or
    the row of a conversation its chat moved past (gateway/session_detached.py), which the chat's /new
    ended."""
    from gateway.session_runtime_workers import tracked_write
    live = authority.sessions.get(ref.session_id)
    if live is not None and live.detached:
        from gateway.session_api import reopen_api_session as reopen
    else:
        from gateway.session_local_recovery import reopen_local_session as reopen
    await tracked_write(authority, partial(reopen, authority, ref))


async def note_if_unviewed(authority, ref, row):
    """The claimed *row*'s response when it was written as a note instead of running, else None.
    It is the FIFO head, so the note lands after every input committed before it and before every
    input committed after; the viewer check and the decision share one loop step."""
    from gateway.session_viewer_close import watched
    live = authority.sessions.get(ref.session_id)
    descriptor = _noted_descriptor(row)
    held = stop_held(live, row)
    if descriptor is None and held:
        # A Stop holds every automation producer, not only the completion kinds that are noted
        # when nobody watches: a cron relay, a route wake or an internal note is noted too.
        descriptor = _row_descriptor(row) or {'identity': str(row.get('request_id') or '')}
    if live is not None and getattr(live, 'stop_parked', None) and not held:
        # The texts a Stop cancelled land as notes before this (the user's next) turn runs.
        await flush_parked_notes(authority, ref, live)
    if live is not None and (watched(live) or (descriptor is None and 'local_automation_v1' not in row['payload'])):
        live.unattended_wakes = 0  # someone is watching, or the user sent this: recoveries count afresh
    if descriptor is None:
        return None
    identity = descriptor.get('identity') or row.get('request_id') or ''
    if _producer(identity) == 'cron-report':
        # Never fall through to a turn, even on missing live state or a refused readback.
        from gateway.session_cron_report import write_report
        await write_report(authority, ref, row)
        return ''
    # A foreground command a mid-turn user message cut off (``preempted``): the turn that answered the
    # message has replied and ended, so its exit is a note the next turn reads, watched or not.
    preempted = descriptor.get('preempted') is True
    if not held and not preempted and (
            live is None or (watched(live) and _producer(identity) not in _ALWAYS_NOTED)
            or _wakes_unviewed_parent(authority, ref.session_id, live, descriptor)):
        # The claim left a closed row closed for a note; the turn reopens it as any first turn does, except
        # a Kanban wake's row its claim already reopened, and a finished cron run about to refuse this input.
        from gateway.session_cron import refuses_input
        kanban = _producer(descriptor['identity']) in _RESUMING_PRODUCERS
        stored = _session_row(authority, ref.session_id) if kanban else None
        if (stored is None or stored.end_reason is not None) and not refuses_input(authority, ref, row):
            await reopen_for_turn(authority, ref)
        return None
    return await _write_note(authority, ref, row, descriptor, live)


async def _write_note(authority, ref, row, descriptor, live):
    """Record *row*'s text as a completion note in its transcript (no model call), keyed by its
    admission so a retry never duplicates it."""
    from gateway.session_persistence import authority_persistence
    from gateway.session_runtime_workers import tracked_write
    from gateway.session_viewer_close import _physical_target
    identity = str(descriptor.get('identity') or row.get('request_id') or '')
    from session_rules.display_kinds import notice_presentation
    # A note is always a producer's result: it declares notice presentation.
    metadata = notice_presentation({'completion_note': sorted(set(descriptor.get('identities') or ()) | {identity})})
    metadata.update({key: descriptor[key] for key in ('display_text', 'notification_category', 'plugin_card')
                     if key in descriptor})
    target = _physical_target(authority, ref.session_id)
    await tracked_write(authority, partial(
        authority_persistence(authority).messages.append_completion_note, target, row['admission_id'],
        _row_text(row['payload']), descriptor.get('display_kind', 'internal_notification'), metadata))
    refresh = getattr(authority.runner, '_refresh_agent_cache_message_count', None)
    if refresh is not None and live is not None:  # the owner's own row: a cached agent stays, as after a turn's writes
        await refresh(live.route, target)
    if 'plugin_card' in descriptor:  # viewers attached now paint it; a later one hydrates the row
        card = {**descriptor['plugin_card'], 'text': descriptor['display_text']}
        live.event_stream.publish(ref.session_id, card, event_type='plugin.card')
    authority.pending_results[row['admission_id']] = {'result': {'final_response': '', 'messages': []}, 'usage': {}}
    return ''


async def flush_parked_notes(authority, ref, live):
    """Write the automation texts a user Stop cancelled into the transcript as completion notes,
    keyed by their admission, before the next turn is built: that turn (the user's) reads them as
    context instead of the notes starting turns of their own."""
    from gateway.session_persistence import authority_persistence
    from gateway.session_runtime_workers import tracked_write
    from gateway.session_viewer_close import _physical_target
    parked = list(getattr(live, 'stop_parked', ()) or ())
    if not parked:
        return
    target = _physical_target(authority, ref.session_id)
    for item in parked:
        descriptor = item.get('descriptor') or {}
        key = str(item.get('request_id') or item['admission_id'])
        metadata = {'completion_note': sorted(set(descriptor.get('identities') or ()) | {key})}
        metadata.update({key2: descriptor[key2] for key2 in ('display_text', 'notification_category', 'plugin_card')
                         if key2 in descriptor})
        try:
            await tracked_write(authority, partial(
                authority_persistence(authority).messages.append_completion_note, target, item['admission_id'],
                item['text'], descriptor.get('display_kind', 'internal_notification'), metadata))
        except Exception:
            logger.exception('Could not write the stopped automation note %s (%s)',
                             item['admission_id'], (item['text'] or '')[:80])
            continue  # kept for the next boundary: the note is never dropped, only delayed
        live.stop_parked[:] = [p for p in live.stop_parked if p.get('admission_id') != item['admission_id']]
    refresh = getattr(authority.runner, '_refresh_agent_cache_message_count', None)
    if refresh is not None and not live.stop_parked:
        await refresh(live.route, target)
