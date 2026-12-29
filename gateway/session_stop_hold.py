"""``session.release_stop_hold``: a person's turn on a legacy backend ends this owner's Stop hold.

A user Stop parks the session (``LiveSession.stop_hold``, ``SessionAuthority._cancel_queued_for_stop``):
automation input (a teammate delivery, a cron relay, a background-process completion) is written as
a note instead of starting a turn until the person's next message. That message ends the hold when
it is claimed here (``_stamp_claim``) or steers the running turn here.

Pantheon's socket is on the legacy ``hermes serve`` backend. Its Stop reaches this owner
(``tui_gateway.owner_forward.forward_interrupt``), but once the owner's ledger is idle the person's
next message runs on serve, so this owner never saw it and the hold stayed: every later teammate
message and cron relay was a silent note until the session happened to retire. Serve calls this verb
when it starts that person's turn locally (``owner_forward.release_stop_hold``).

Only a live session can hold: a retired or never-restored one is answered ``released: false``
without being restored, so the call never brings a conversation back into memory. Stop texts the
hold parked (``stop_parked``) stay parked: the next turn this owner runs writes them as notes first
(``session_completion_notes.note_if_unviewed``).
"""
from functools import partial

from persistence.core.errors import AuthorityRefusal

CAPABILITY = 'session:control'


def handlers(connection):
    return {'session.release_stop_hold': partial(release_stop_hold, connection)}


async def release_stop_hold(connection, ref, params):
    authority, actor = connection.authority, connection.actor
    if authority.sessions.get(ref.session_id) is None:
        # Nothing is held off a live session. Refuse what ``authorize`` would refuse before its
        # restore, so the answer does not depend on whether the caller may control the session.
        from gateway.session_authorities import require_serving
        require_serving(authority)
        if actor.profile_id != authority.profile_id or ref.profile_id != authority.profile_id:
            raise AuthorityRefusal('profile_mismatch')
        if CAPABILITY not in actor.capabilities:
            raise AuthorityRefusal('permission_denied')
        return {'session_id': ref.session_id, 'released': False}
    authority.authorize(actor, ref, CAPABILITY)
    live = authority.sessions.get(ref.session_id)
    if live is None:
        return {'session_id': ref.session_id, 'released': False}
    # The lock a Stop sets the hold under (``_cancel_queued_for_stop``): a release never interleaves
    # with a Stop's list-and-cancel.
    async with live.mutation_lock:
        held = bool(live.stop_hold)
        live.stop_hold = False
    return {'session_id': ref.session_id, 'released': held}
