"""Show a legacy session the turns its gateway owner runs (Stop for turns this client did not start).

Pantheon's socket is on the legacy ``hermes serve`` backend while a Bot Chat's automation turns run
on the gateway's durable ledger: a cron relay (``deliver: bot-chat``), a teammate's ``message_agent``
/ ``bot_relay`` delivery, a background-process completion wake-up. This backend's own session record
is idle for those turns and the owner's frames never reach it, so the client showed nothing running
and offered no Stop, although ``session.interrupt`` here already reaches the owner
(``owner_forward.forward_interrupt``).

A watch fixes that. While the client keeps the session open, one thread per legacy session reads the
gateway's ledger for the chat once a second, on one store handle it keeps for its lifetime. While an
admission is ``started`` (the owner is running a turn for the chat) the watch attaches to the owner
(read-only ``session.resume``, no transcript) and relays the owner's ``message.start`` and
``message.complete`` for that chat; once nothing is started it detaches. Queued-only work does not
attach (it attaches the moment the row starts), so an idle chat is not held open on the owner and its
retirement, and with it the end of a Stop's automation hold, keeps its old timing. An unreadable
ledger counts as neither idle nor busy: the watch keeps what it has and reads again.

The client shows the turn running, its Stop goes through ``session.interrupt`` as usual, and at
``message.complete`` it re-reads the stored transcript the owner wrote (deltas stay off, as for a
forwarded prompt). Frames a forwarded prompt's own relay also carries are sent once (``first_relay``).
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
#: Admission states that mean the owner is running a turn for the chat.
RUNNING = frozenset({"started"})
#: How often the watch reads the ledger, and how often an attached watch re-checks it between frames.
WATCH_POLL_S = 1.0
#: Wait after the owner or the store could not be reached, doubled up to the cap.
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


class _Watch:
    def __init__(self, sid: str, session: dict, key: str, home: Path, emit):
        self.sid, self.session, self.key, self.home, self.emit = sid, session, key, home, emit
        self.open_generation = None  # the owner claim relayed as started and not yet completed
        self.bot_chat = None  # read once: whether the chat is the profile's Bot Chat
        self._store = None  # the persistence handle the watch reads the ledger with
        self._store_cm = None

    def live(self) -> bool:
        return not self.session.get("_finalized") and self.session.get("_owner_watch") is self

    # ── ledger reads ────────────────────────────────────────────────────────
    def _open_store(self) -> None:
        from tui_gateway import server
        from tui_gateway.store_handles import _is_handle
        cm = server._session_db(self.session)
        db = cm.__enter__()
        if not _is_handle(db):
            cm.__exit__(None, None, None)
            return
        self._store, self._store_cm = db, cm

    def _close_store(self) -> None:
        cm, self._store, self._store_cm = self._store_cm, None, None
        if cm is not None:
            with contextlib.suppress(Exception):
                cm.__exit__(None, None, None)

    def _running(self):
        """True while the owner runs a turn for the chat, False when it runs none, None when unreadable."""
        from bots.roster_probe import BOT_CHAT_TITLE
        try:
            if self._store is None:
                self._open_store()
            if self._store is None:
                return None
            if self.bot_chat is None:
                self.bot_chat = (self._store.sessions.get_title(self.key) or "").strip() == BOT_CHAT_TITLE
            return self._store.admissions.has_pending(session_ids=(self.key,), statuses=RUNNING)
        except Exception:  # health: allow BLE001 -- an unreadable store is neither idle nor busy: read again
            logger.debug("owner watch: could not read the ledger for %s", self.key, exc_info=True)
            self._close_store()  # a broken handle is reopened on the next read
            return None

    def _sleep(self, seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while self.live() and (left := deadline - time.monotonic()) > 0:
            time.sleep(min(WATCH_POLL_S, left))

    # ── the watch loop ──────────────────────────────────────────────────────
    def run(self) -> None:
        try:
            running = None
            for attempt in range(_START_READS):
                if (running := self._running()) is not None or not self.live():
                    break
                if attempt + 1 < _START_READS:
                    self._sleep(WATCH_RETRY_S)
            # Only a chat the gateway runs turns for: its Bot Chat, or one the owner is running a turn in.
            if running is None or not (self.bot_chat or running):
                return
            retry = WATCH_RETRY_S
            while self.live():
                if self.open_generation is None:
                    running = self._running()
                    if running is None:
                        self._sleep(WATCH_RETRY_S)  # unreadable: keep what we have and read again
                        continue
                    if not running:
                        if not self.bot_chat:
                            return  # another chat's gateway turn is over: the next resume watches it again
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
            self._close_store()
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
        """Attach to the owner and relay its turn frames for this chat until it runs no turn for it."""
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
                    running = await asyncio.to_thread(self._running)
                    if running is False:
                        if self.open_generation is not None:
                            # The ledger says the turn is over but its completion frame never came: settle
                            # the client's bubble (the client re-reads the transcript the owner wrote).
                            self._relay("message.complete", self.open_generation, {"text": ""})
                        return  # no turn running for this chat: detach until the ledger starts one
                    continue  # running, or unreadable for now: stay attached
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
