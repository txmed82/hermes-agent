"""Show a legacy session the turns its gateway owner runs (Stop for turns this client did not start).

Pantheon's socket is on the legacy ``hermes serve`` backend while a Bot Chat's automation turns run
on the gateway's durable ledger: a cron relay (``deliver: bot-chat``), a teammate's ``message_agent``
/ ``bot_relay`` delivery, a background-process completion wake-up. This backend's own session record
is idle for those turns and the owner's frames never reach it, so the client showed nothing running
and offered no Stop, although ``session.interrupt`` here already reaches the owner
(``owner_forward.forward_interrupt``).

A watch fixes that. While the client keeps the session open, one thread per legacy session reads the
gateway's ledger for the chat once a second (a local read). When the ledger holds work, the watch
attaches to the owner (read-only ``session.resume``, no transcript) and relays the owner's
``message.start`` and ``message.complete`` for that chat until the work is over, then detaches, so an
idle chat is not held open on the owner (its retirement, and with it the end of a Stop's automation
hold, keeps its old timing). The client shows the turn running, its Stop goes through
``session.interrupt`` as usual, and at ``message.complete`` it re-reads the stored transcript the owner
wrote (deltas stay off, as for a forwarded prompt). Frames a forwarded prompt's own relay also carries
are sent once (``first_relay``).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
import time
from collections import OrderedDict
from pathlib import Path

logger = logging.getLogger(__name__)

#: Owner frames relayed onto the legacy session.
WATCHED = frozenset({"message.start", "message.complete"})
#: Ledger states that mean the owner has work for the chat (a running turn or one about to start).
LEDGER_BUSY = frozenset({"started", "queued", "registered", "running"})
#: How often the watch reads the ledger, and how often an attached watch re-checks it between frames.
WATCH_POLL_S = 1.0
#: Wait before re-attaching after the owner could not be reached, doubled up to the cap.
WATCH_RETRY_S = 5.0
WATCH_RETRY_MAX_S = 60.0
#: Owner claims remembered per session for ``first_relay``.
_RELAYED_MEMO = 64
#: Ledger reads at the watch's start before an unreadable store counts as "nothing to watch".
_START_READS = 3

_lock = threading.Lock()


def first_relay(session: dict, generation, event_type: str) -> bool:
    """True the first time this owner claim's ``event_type`` frame is relayed onto ``session``.

    A forwarded prompt's relay and the session's watch both see the owner's frames for the same turn;
    the client must get that turn's start and completion once. A frame without a claim generation is
    never deduplicated."""
    if type(generation) is not int:
        return True
    key = (generation, event_type)
    with _lock:
        seen = session.setdefault("_owner_relayed", OrderedDict())
        if key in seen:
            return False
        seen[key] = True
        while len(seen) > _RELAYED_MEMO:
            seen.popitem(last=False)
        return True


def _ledger(session: dict, key: str):
    """``(is the chat the profile's Bot Chat, the ledger's pending status)`` for ``key``; None when unreadable."""
    from tui_gateway import server
    from tui_gateway.store_handles import _persistence_for
    from bots.roster_probe import BOT_CHAT_TITLE
    try:
        with server._session_db(session) as db, _persistence_for(db) as persistence:
            if persistence is None:
                return None
            title = (persistence.sessions.get_title(key) or "").strip()
            return title == BOT_CHAT_TITLE, persistence.runtime.pending_ledger_status(key)
    except Exception:  # health: allow BLE001 -- an unreadable store is read again on the next poll
        logger.debug("owner watch: could not read the ledger for %s", key, exc_info=True)
        return None


class _Watch:
    def __init__(self, sid: str, session: dict, key: str, home: Path, emit):
        self.sid, self.session, self.key, self.home, self.emit = sid, session, key, home, emit
        self.open_generation = None  # the owner claim relayed as started and not yet completed

    def live(self) -> bool:
        return not self.session.get("_finalized") and self.session.get("_owner_watch") is self

    def _busy(self) -> bool:
        read = _ledger(self.session, self.key)
        return read is not None and read[1] in LEDGER_BUSY

    def _first_read(self):
        """The watch's first ledger read; a store unreadable for a moment is read again a few times."""
        for attempt in range(_START_READS):
            if (read := _ledger(self.session, self.key)) is not None or not self.live():
                return read
            if attempt + 1 < _START_READS:
                self._sleep(WATCH_RETRY_S)
        return None

    def _sleep(self, seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while self.live() and (left := deadline - time.monotonic()) > 0:
            time.sleep(min(WATCH_POLL_S, left))

    def run(self) -> None:
        try:
            read = self._first_read()
            # Only a chat the gateway runs turns for: its Bot Chat, or one with work on the ledger now.
            if read is None or not (read[0] or read[1] in LEDGER_BUSY):
                return
            bot_chat = read[0]
            retry = WATCH_RETRY_S
            while self.live():
                if self.open_generation is None and not self._busy():
                    if not bot_chat:
                        return  # another chat's gateway work is over: the next resume watches it again
                    self._sleep(WATCH_POLL_S)
                    continue
                try:
                    asyncio.run(self._attend())
                    retry = WATCH_RETRY_S
                except Exception as exc:  # health: allow BLE001 -- owner down, restarting or refusing: retried
                    logger.debug("owner watch for %s: %s", self.key, exc)
                    self._sleep(retry)
                    retry = min(retry * 2, WATCH_RETRY_MAX_S)
                    continue
                self._sleep(WATCH_POLL_S)
        finally:
            with _lock:
                if self.session.get("_owner_watch") is self:
                    self.session.pop("_owner_watch", None)

    def _relay(self, event_type: str, generation, payload: dict) -> None:
        if event_type == "message.start":
            self.open_generation = generation
        else:
            # Only a claim's own completion ends the turn on the client. A completion with no claim
            # generation (a queued admission cancelled or refused) or for another claim, while one is
            # open, must not mark the chat idle under the turn that is still running.
            if type(generation) is not int or (self.open_generation is not None
                                               and generation != self.open_generation):
                return
            self.open_generation = None
        if first_relay(self.session, generation, event_type):
            self.emit(event_type, self.sid, payload)

    async def _attend(self) -> None:
        """Attach to the owner and relay its turn frames for this chat until it has no work left for it."""
        from tui_gateway.owner_forward import _payload_for, connect_owner, discover_owner
        endpoint = await asyncio.to_thread(discover_owner, self.home)
        async with connect_owner(self.home, endpoint) as client:
            attached = await client.rpc("session.resume", session_id=self.key, omit_messages=True)
            target = str(attached.get("session_id") or self.key)
            generation = attached.get("execution_generation")
            if attached.get("running") is True:
                # A turn already under way when the client opened the chat (or the watch re-attached).
                if generation != self.open_generation:
                    self._relay("message.start", generation, {})
            elif self.open_generation is not None:
                # The owner was lost mid-turn and that turn is over now: settle the client's bubble.
                self._relay("message.complete", self.open_generation, {"text": ""})
            while self.live():
                try:
                    async with asyncio.timeout(WATCH_POLL_S):
                        frame = await client.events.get()
                except TimeoutError:
                    if not await asyncio.to_thread(self._busy):
                        if self.open_generation is not None:
                            # The ledger says the turn is over but its completion frame never came: settle
                            # the client's bubble (the client re-reads the transcript the owner wrote).
                            self._relay("message.complete", self.open_generation, {"text": ""})
                        return  # the owner's work for this chat is over: detach until the ledger has more
                    continue
                if isinstance(frame, BaseException):
                    return  # the owner connection closed: the next ledger read decides whether to re-attach
                params = frame.get("params") if isinstance(frame, dict) else None
                if not isinstance(params, dict) or params.get("type") not in WATCHED:
                    continue
                if params.get("session_id") not in (target, self.key):
                    continue
                payload = _payload_for(params["type"], params.get("payload"))
                if payload is not None:
                    self._relay(params["type"], params.get("execution_generation"), payload)


def watch_owner(sid: str, session: dict, *, home: Path | None = None, emit=None) -> bool:
    """Start the owner watch for this legacy session unless one runs; True when one was started.

    Never blocks the caller: the ledger reads, owner discovery and attach run on the watch's thread,
    which ends when the session is finalized (or at once for a chat the gateway runs no turns for)."""
    from tui_gateway import server
    key = str(session.get("session_key") or "")
    if not key or session.get("_finalized"):
        return False
    home = Path(home or session.get("profile_home") or server._hermes_home).resolve()
    with _lock:
        if session.get("_owner_watch") is not None:
            return False
        watch = _Watch(sid, session, key, home, emit or server._emit)
        session["_owner_watch"] = watch
    from agent.memory_provider import spawn_context_thread
    try:
        spawn_context_thread(watch.run, name=f"owner-watch-{key[:24]}").start()
    except Exception:
        with _lock, contextlib.suppress(Exception):
            if session.get("_owner_watch") is watch:
                session.pop("_owner_watch", None)
        raise
    return True
