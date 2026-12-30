"""Serve -> owner cutover for one typed prompt (RT-37, #140385).

A legacy ``hermes serve`` backend (no session authority) refuses a turn while the gateway's durable
ledger holds work for the same stored session (``session_lifecycle._canonical_ledger_refusal``): a
legacy turn would run beside the canonical FIFO and write the transcript twice. A Bot Chat the
gateway also owns hits that on every gateway turn, so the user's own Desktop prompt was refused
``SESSION_NOT_OWNED`` and the card offered "Start new session".

The #106742 contract is one owner and one FIFO, with clients that submit. So the prompt goes to the
owner instead: this backend dials the ready gateway serving the session's profile home, attaches to
the session and admits the prompt into its durable FIFO (``prompt.submit`` with a fresh submission
id). The owner runs it after the current turn, exactly once; nothing runs here. The owner's frames
for THAT admission are relayed onto the Desktop's live session, so the client sees an ordinary
queued send that later streams and completes. If the relay loses the owner, an empty
``message.complete`` settles the bubble and the client re-reads the stored transcript the owner
writes. An ``unknown`` admission is never forwarded: only Discard resolves it.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
import uuid
from collections import OrderedDict
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path
from typing import Any

from tui_gateway.owner_watch import first_relay

logger = logging.getLogger(__name__)

#: Ledger states a forwarded prompt may wait behind: they end on their own.
FORWARDABLE_LEDGER_STATES = frozenset({"started", "queued", "registered", "running"})
#: How long ``prompt.submit`` waits for the owner's admission receipt.
ADMIT_TIMEOUT_S = 30.0
#: Ceiling on one relay; the owner keeps the work either way (it is durable).
RELAY_TIMEOUT_S = 6 * 3600.0
#: How long a Stop forwarded to the owner may take before the local interrupt is tried instead.
INTERRUPT_ADMIT_TIMEOUT_S = 10.0
#: How often an idle relay re-checks that its Desktop session still exists: a closed session
#: releases the thread and the owner socket without waiting for the owner's next frame.
RELAY_FINALIZE_POLL_S = 1.0
#: Owner turn frames relayed for the forwarded admission. Not its deltas: a Desktop turn that streamed
#: nothing re-reads the stored transcript at ``message.complete``, which brings the user's own row
#: (written by the owner, not by this backend) and the reply in their committed order.
_RELAYED = frozenset({"message.start", "message.complete"})
#: The owner's ``prompt.submit`` refusals raised before its durable write (dispatcher, ``authorize``,
#: ``submission``, the admission gate, and the ledger's own checks inside the rolled-back write): only
#: these prove nothing will run. ``storage_unavailable`` and an internal error can also come from the
#: pending publication AFTER the commit (``SessionAuthority._admitted``), so they are never listed.
#: ``not_found`` can follow the commit too, when the session is deleted meanwhile (``_handle``), but a
#: session row is deleted only with its admissions (``ON DELETE RESTRICT``), so that one never runs.
_REFUSED_BEFORE_COMMIT = frozenset({
    "invalid_params", "runtime_draining", "runtime_retired", "profile_mismatch", "permission_denied",
    "not_found", "stale_epoch", "admission_conflict", "queue_full"})


class OwnerUnavailable(RuntimeError):
    """The owner could not take the prompt; ``str(exc)`` names why for the refusal."""


class OwnerNotRunning(OwnerUnavailable):
    """No ready gateway serves the home: nothing will end the ledger's work on its own."""


class OwnerUnconfirmed(OwnerUnavailable):
    """The owner's admission receipt did not arrive in time. The relay keeps going, so the prompt
    may still be (or already be) queued there: never "nothing was sent", never a retry."""


def discover_owner(home: Path):
    """The ready gateway endpoint serving ``home``. Discovery only: never starts one."""
    from hermes_cli.gateway_runtime import discover_gateway_endpoint
    discovery = discover_gateway_endpoint(home, timeout=5)
    if discovery.state != "ready" or discovery.endpoint is None:
        raise OwnerNotRunning(f"the gateway that owns it is {discovery.state}")
    return discovery.endpoint


@contextlib.asynccontextmanager
async def connect_owner(home: Path, endpoint, *, scope=None, max_size: int | None = None):
    """A ``GatewayClient`` on ``endpoint``, the ready gateway serving ``home``; ``scope``: the
    ticket's profile scope (``"host"``: the one native Desktop holds); ``max_size``: the largest
    answer frame accepted (the client path's bound: a forwarded prompt's answer carries the
    session's whole resume snapshot, which passes websockets' 1 MiB default on a long chat)."""
    from hermes_cli import gateway_client
    from hermes_cli.gateway_client import GATEWAY_WS_PROTOCOL, GatewayClient, _session_ticket, gateway_ws_target
    from websockets.asyncio.client import connect

    if max_size is None:
        max_size = gateway_client.DEFAULT_MAX_FRAME_BYTES
    ticket = await asyncio.to_thread(_session_ticket, home, endpoint, scope=scope)
    url, protocols = gateway_ws_target(endpoint, ticket)
    # Loopback owner dial: never through HTTP(S)_PROXY (websockets>=14 honours it by default).
    async with connect(url, subprotocols=protocols, open_timeout=10, proxy=None, max_size=max_size,
                       **gateway_client.gateway_owner_keepalive(url)) as ws:
        if ws.subprotocol != GATEWAY_WS_PROTOCOL:
            raise OwnerUnavailable("the gateway answered with another protocol")
        async with GatewayClient(ws) as client:
            yield client


def forwardable(refusal: Any, session: dict, text: Any, params: dict) -> bool:
    """Whether a ledger refusal of this ``prompt.submit`` can go to the owner instead."""
    if getattr(refusal, "ledger_status", None) not in FORWARDABLE_LEDGER_STATES:
        return False
    return (isinstance(text, str) and bool(text.strip()) and not session.get("attached_images")
            and not session.get("attached_media")  # the owner's prompt.submit cannot carry a staged clip
            and not any(params.get(key) is not None for key in (
                "truncate_before_user_ordinal", "truncate_before_row_id", "truncate_before_message_id")))


def _payload_for(event_type: str, payload: Any) -> dict | None:
    """The owner payload projected onto this wire's contract for ``event_type`` (None: drop it)."""
    from tui_gateway.contracts.registry import EVENTS
    contract = EVENTS.get(event_type)
    if contract is None or contract.payload is None or not isinstance(payload, dict):
        return None
    shaped = {key: value for key, value in payload.items() if key in contract.payload.model_fields}
    from pydantic import ValidationError
    try:
        contract.payload.model_validate(shaped)
    except ValidationError:
        if event_type != "message.complete":
            return None
        shaped = {"text": payload.get("text") if isinstance(payload.get("text"), str) else ""}
    return shaped


class _Relay:
    def __init__(self, sid: str, session: dict, key: str, home: Path, endpoint, text: str, emit,
                 goal_resume: str | None = None, verb: str | None = None, compressing: bool = False):
        self.goal_resume = goal_resume
        self.sid, self.session, self.key, self.home, self.text, self.emit = sid, session, key, home, text, emit
        self.endpoint, self.listed = endpoint, None
        self.verb = verb
        self.compressing = compressing
        self.admitted: Future = Future()
        self.request_id = "desktop-forward-" + uuid.uuid4().hex

    def run(self) -> None:
        try:
            asyncio.run(self._run())
        except BaseException as exc:  # health: allow BLE001 -- thread boundary: handed to the waiting submit or logged with traceback
            if not self.admitted.done():
                self.admitted.set_exception(exc)
            else:
                logger.warning("owner relay for %s ended: %s", self.key, exc, exc_info=True)

    async def _run(self) -> None:
        async with connect_owner(self.home, self.endpoint) as client:
            # History is not used: only session_id. A stored transcript past the frame cap
            # (8 MiB) closed the socket before prompt.submit (#145215, kvnloo).
            attached = await client.rpc("session.resume", session_id=self.key, omit_messages=True)
            target = str(attached.get("session_id") or self.key)
            # A mid-turn prompt goes into the owner's RUNNING turn (session.steer / session.redirect,
            # the same call the TUI and Desktop make) instead of waiting behind it in the FIFO. The
            # owner's busy mode is authoritative (its session override wins over the profile default).
            # Only a running turn can take a correction: an idle owner needs no busy-mode read.
            verb = await self._verb_for(client, target) if attached.get("running") is True else None
            corrected = await self._correct(client, target, attached, verb)
            if corrected is not None:
                self.admitted.set_result(corrected)
                # A folded-in message mints no admission of its own: wait for the running claim's
                # completion (matched by the generation this relay steered into) and settle the
                # client's bubble so it cannot stay "working" when it never saw that turn's frames.
                await self._settle_after_correct(client, attached.get("execution_generation"))
                return
            receipt = await self._submit(client, target)
            if receipt.get("voice_stopped") is True:
                # TUI-26: the owner took a typed stop phrase as the end of its LOCAL voice chat and
                # admitted nothing: there is no turn to relay.
                self.admitted.set_result(receipt)
                return
            admission_id = receipt.get("admission_id")
            if not isinstance(admission_id, str) or receipt.get("status") not in ("queued", "started", "terminal"):
                raise OwnerUnavailable("the gateway did not admit it")
            self.admitted.set_result(receipt)
            logger.info("forwarded Desktop prompt for %s to the owner FIFO: admission=%s",
                        self.key, admission_id)
            await self._relay(client, admission_id)

    async def _verb_for(self, client, target: str) -> str | None:
        """The correction verb the OWNER's session uses: its ``config.get key=busy`` answer (session
        override, else the owner profile's display.busy_input_mode). Falls back to the verb from this
        backend's config when an older owner does not answer. A compression in flight demotes both to
        queue (a correction reaching the provider mid-compression aborts it, #61042)."""
        verb = self.verb
        try:
            reply = await client.rpc("config.get", session_id=target, key="busy")
        except Exception as exc:  # health: allow BLE001 -- an older/refusing owner keeps the local verb
            logger.debug("owner busy mode read failed for %s: %s", self.key, exc)
        else:
            mode = reply.get("value") if isinstance(reply, dict) else None
            if mode in ("steer", "interrupt", "queue"):
                verb = {"steer": "steer", "interrupt": "redirect"}.get(mode)
        return None if (verb and self.compressing) else verb

    async def _correct(self, client, target: str, attached: dict, verb: str | None):
        """Hand this prompt to the owner's running turn: ``{"status": "steered"|"redirected"}`` when
        the owner accepted it, None when there is no running turn, the busy mode is queue, or the owner
        refused (the caller then queues it in the owner's FIFO). The owner's ``session.steer`` answers
        ``status: queued`` on acceptance; ``rejected`` (no live agent / stale generation) or any
        refusal error falls back to the queue, never drops the text."""
        if verb is None or attached.get("running") is not True:
            return None
        generation = attached.get("execution_generation")
        if type(generation) is not int:
            return None
        try:
            reply = await client.rpc(f"session.{verb}", session_id=target, text=self.text,
                                     execution_generation=generation)
        except Exception as exc:  # health: allow BLE001 -- any refusal falls back to the FIFO queue
            logger.info("owner %s failed for %s; queueing the prompt instead: %s", verb, self.key, exc)
            return None
        if not isinstance(reply, dict):
            return None
        status = reply.get("status")
        if verb == "steer" and status in ("queued", "steered"):
            return {"status": "steered", "text": self.text}
        if verb == "redirect" and status == "redirected":
            return {"status": "redirected", "text": self.text}
        return None

    async def _settle_after_correct(self, client, generation) -> None:
        """Wait for the running turn this prompt joined to finish, then emit an empty completion.

        The steered text creates no admission, so the running claim's own ``message.complete`` (its
        frame carries that claim's ``execution_generation``; a queued-admission settlement frame
        does not) is the terminal event. The empty completion only settles the client's bubble: the
        client re-reads the stored transcript there (Pantheon and Desktop both do), and a turn the
        same connection already relays still delivers its real completion separately."""
        settled = False
        try:
            async with asyncio.timeout(RELAY_TIMEOUT_S):
                while not settled and not self.session.get("_finalized"):
                    try:
                        async with asyncio.timeout(RELAY_FINALIZE_POLL_S):
                            frame = await client.events.get()
                    except TimeoutError:
                        continue
                    if isinstance(frame, BaseException):
                        return
                    params = frame.get("params") if isinstance(frame, dict) else None
                    if (not isinstance(params, dict) or params.get("type") != "message.complete"
                            or params.get("execution_generation") != generation):
                        continue
                    # The session's owner watch may have relayed this completion already (owner_watch).
                    if first_relay(self.session, generation, "message.complete"):
                        self.emit("message.complete", self.sid, {"text": ""})
                    settled = True
        finally:
            # Unless the session's owner watch already settled this claim (owner_watch).
            if (not settled and not self.session.get("_finalized")
                    and first_relay(self.session, generation, "message.complete")):
                self.emit("message.complete", self.sid, {"text": ""})

    async def _submit(self, client, target: str) -> dict:
        """``prompt.submit`` on the owner. Once the request is handed to the socket, only a received
        refusal the owner raises before its write (``_REFUSED_BEFORE_COMMIT``) proves nothing was
        queued: a lost connection, a missing answer or any other error may follow the owner's durable
        commit (a gateway restart mid-forward, a storage error publishing the pending list), so it is
        unconfirmed, never "nothing was sent" (a resend would run a second copy)."""
        from hermes_cli.gateway_client import GatewayRPCError
        try:
            return await client.rpc("prompt.submit", session_id=target, text=self.text,
                                    submission_id=self.request_id,
                                    **({"goal_resume": self.goal_resume} if self.goal_resume else {}))
        except Exception as exc:
            # The owner names its refusal in ``data.reason``; ``message`` may be a display string.
            reason = exc.data.get("reason", str(exc)) if isinstance(exc, GatewayRPCError) else None
            if isinstance(reason, str) and reason in _REFUSED_BEFORE_COMMIT:
                raise
            raise OwnerUnconfirmed("the gateway did not confirm it") from exc

    def _pending(self, params: dict, admission_id: str) -> None:
        """The owner's pending list as this wire's ``pending_submissions``, this admission only: the
        Desktop's queued-row card while it waits, retired once the owner starts it."""
        rows = (params.get("payload") or {}).get("pending")
        if not isinstance(rows, list):
            return
        listed = [{"admission_id": admission_id, "status": "queued", "user": self.text, "input_id": self.request_id}
                  for row in rows if isinstance(row, dict) and row.get("admission_id") == admission_id
                  and row.get("status") == "queued"]
        if listed != self.listed:
            self.listed = listed
            self.emit("session.info", self.sid, {"stored_session_id": self.key, "pending_submissions": listed})

    async def _relay(self, client, admission_id: str) -> None:
        settled = False
        generation = None  # the admission's claim, once a frame names it
        try:
            async with asyncio.timeout(RELAY_TIMEOUT_S):
                while not settled and not self.session.get("_finalized"):
                    try:
                        async with asyncio.timeout(RELAY_FINALIZE_POLL_S):
                            frame = await client.events.get()
                    except TimeoutError:
                        continue
                    if isinstance(frame, BaseException):
                        return
                    params = frame.get("params") if isinstance(frame, dict) else None
                    if not isinstance(params, dict):
                        continue
                    if params.get("type") == "session.info":
                        self._pending(params, admission_id)
                        continue
                    if params.get("admission_id") != admission_id:
                        continue
                    if type(params.get("execution_generation")) is int:
                        generation = params["execution_generation"]
                    event_type = params.get("type")
                    if event_type not in _RELAYED:
                        continue
                    payload = _payload_for(event_type, params.get("payload"))
                    if payload is None:
                        continue
                    if event_type == "message.start":
                        for key in ("user_text", "user_attachment_refs", "user_submission_id", "user_prompt_deferred"):
                            payload.pop(key, None)
                    elif event_type == "message.complete" and isinstance(payload.get("persisted_turn"), dict):
                        if payload["persisted_turn"].get("submission_id") == self.request_id:
                            payload["persisted_turn"] = {
                                k: v for k, v in payload["persisted_turn"].items() if k != "submission_id"
                            }
                    # The session's owner watch sees the same owner frames: the client gets each once.
                    if first_relay(self.session, params.get("execution_generation"), event_type):
                        self.emit(event_type, self.sid, payload)
                    settled = event_type == "message.complete"
        finally:
            if (not settled and not self.session.get("_finalized")
                    and first_relay(self.session, generation, "message.complete")):
                # Lost the owner mid-relay: the work is durable and still runs there. An empty
                # completion settles the bubble (unless the owner watch already relayed this claim's
                # completion); the client re-reads the stored transcript.
                self.emit("message.complete", self.sid, {"text": ""})


#: Calls that wait on another machine (an SSH machine is connected and its Hermes started first).
_MACHINE_CALL_TIMEOUT_S = {"groups.peer.seat": 240.0, "groups.peer.reachable": 90.0}


def forward_rpc(home: Path, endpoint, method: str, params: dict) -> Any:
    """One request/answer RPC on the owner serving ``home`` (Group Chat calls, WA-19), on the
    host-scoped grant native Desktop itself holds, so a room may seat the served sibling profiles."""
    from gateway.hosted_room_attachments import MAX_ATTACHMENT_BYTES
    # A groups.attachment.download answer carries a whole file as base64: room for the largest
    # one the room store accepts, plus its JSON-RPC envelope.
    frame = (MAX_ATTACHMENT_BYTES + 2) // 3 * 4 + 2 ** 20

    async def call():
        async with connect_owner(home, endpoint, scope="host", max_size=frame) as client:
            return await client.rpc(method, _timeout=_MACHINE_CALL_TIMEOUT_S.get(method), **params)
    return asyncio.run(call())


def _correction_verb(server, session: dict) -> str | None:
    """The owner correction verb for a mid-turn prompt: the same busy-input mode this backend's own
    ``_handle_busy_submit`` would apply (``display.busy_input_mode``), demoted to queue while a
    compression is in flight (a correction reaching the provider mid-compression aborts it, #61042).
    """
    mode = server._load_busy_input_mode()
    if mode in ("steer", "interrupt") and server._session_compression_in_flight(session):
        mode = "queue"
    return {"steer": "steer", "interrupt": "redirect"}.get(mode)


def forward_prompt(sid: str, session: dict, text: str, *, emit=None, home: Path | None = None,
                   goal_resume: str | None = None) -> dict:
    """Admit ``text`` into the owner's FIFO for this session, or steer its running turn; the owner's receipt.

    Raises ``OwnerNotRunning`` when no gateway serves the home, ``OwnerUnavailable`` (or the
    client's refusal) when the owner did not take it, and ``OwnerUnconfirmed`` when the prompt may
    be queued there: the receipt timed out, or the owner was lost or failed after the request was sent."""
    from tui_gateway import server
    key = str(session.get("session_key") or "")
    if not key:
        raise OwnerUnavailable("the chat has no stored session yet")
    home = Path(home or session.get("profile_home") or server._hermes_home).resolve()
    relay = _Relay(sid, session, key, home, discover_owner(home), text, emit or server._emit, goal_resume,
                   verb=_correction_verb(server, session),
                   compressing=server._session_compression_in_flight(session))
    from agent.memory_provider import spawn_context_thread
    spawn_context_thread(relay.run, name=f"owner-forward-{key[:24]}").start()
    try:
        return relay.admitted.result(timeout=ADMIT_TIMEOUT_S)
    except FutureTimeout as exc:
        raise OwnerUnconfirmed("the gateway did not confirm it in time") from exc


def forward_interrupt(session: dict, *, home: Path | None = None) -> bool:
    """Stop the turn the gateway owner is running for this stored session (a user Stop).

    A legacy backend's own record is idle while the gateway's ledger holds ``started`` work for the
    same session (Bot Chat turns, admitted through this module): its local ``session.interrupt``
    would stop nothing. Dial the owner, read its running generation and interrupt that claim — the
    same RPC a client attached to the owner sends, so the owner's Stop semantics (cancel queued
    admissions, release the running turn) apply. True when the owner's running turn was interrupted.
    """
    from tui_gateway import server
    key = str(session.get("session_key") or "")
    if not key:
        return False
    status, unreadable = server._canonical_ledger_pending(session)
    # The ledger's pending status does not name the running head (a queued row can sort first, and
    # a worker execution reports other states), so any pending work is worth a look; the owner's
    # own resume answer says whether a turn is running. An unreadable ledger also tries the owner:
    # failing open to the idle local interrupt is the bug this forward exists to fix.
    if status is None and not unreadable:
        return False
    home = Path(home or session.get("profile_home") or server._hermes_home).resolve()

    async def stop() -> bool:
        endpoint = await asyncio.to_thread(discover_owner, home)
        async with connect_owner(home, endpoint) as client:
            # read-only attach (no transcript): running state plus the claim's generation
            attached = await client.rpc("session.resume", session_id=key, omit_messages=True)
            generation = attached.get("execution_generation")
            if type(generation) is not int:
                return False
            target = str(attached.get("session_id") or key)
            # Recorded before the interrupt is sent: once it is, the owner may hold the chat even if
            # its answer is lost or times out here. A release for a chat that holds nothing is a no-op.
            _remember_stop_hold((str(home), key), target)
            # The owner's UI Stop also cancels the queued admissions it holds (and parks automation
            # wakes); a queued-only workload is therefore stopped here too, not left scheduled.
            await client.rpc("session.interrupt", session_id=target, execution_generation=generation)
            return True

    result: dict = {}

    def run() -> None:
        try:
            result["interrupted"] = asyncio.run(asyncio.wait_for(stop(), timeout=INTERRUPT_ADMIT_TIMEOUT_S))
        except Exception as exc:  # health: allow BLE001 -- logged; the caller falls back to the local interrupt
            result["error"] = exc

    from agent.memory_provider import spawn_context_thread
    worker = spawn_context_thread(run, name=f"owner-interrupt-{key[:24]}")
    worker.start()
    worker.join(timeout=INTERRUPT_ADMIT_TIMEOUT_S + 1.0)
    if worker.is_alive():
        logger.warning("owner interrupt forward for %s timed out", key)
        return False
    if "error" in result:
        logger.warning("owner interrupt forward failed for %s: %s", key, result["error"])
        return False
    # The owner's Stop now holds the chat's automation until the person's next message; that message
    # may run here, where the owner never sees it (``release_stop_hold``, recorded in ``stop``).
    return result.get("interrupted") is True


#: Chats whose owner holds automation after a Stop this backend forwarded: ``(home, session_key)`` ->
#: the owner's session id. Process-wide, so a Stop pressed on one client (Pantheon) is released by the
#: person's next message from any client of this backend (Desktop too).
_stop_holds: OrderedDict[tuple[str, str], str] = OrderedDict()
_stop_holds_lock = threading.Lock()
#: Chats remembered at once; the oldest Stop is forgotten first (its hold then ends at the owner's
#: retirement, as before this record existed).
_STOP_HOLDS_MAX = 256
#: How long one hold release may take on the owner before it is given up (and kept for the next turn).
RELEASE_TIMEOUT_S = 10.0
#: Owner refusals of a hold release that a retry would only repeat.
_RELEASE_FINAL_REFUSALS = frozenset({"unknown_method", "not_found", "permission_denied", "profile_mismatch"})


def release_stop_hold(session: dict, *, home: Path | None = None):
    """A person's turn starts on this backend for a chat whose gateway owner a forwarded Stop parked:
    tell the owner (``session.release_stop_hold``), so a later teammate delivery, cron relay or
    background completion runs as a turn there again instead of being written as a note.

    The owner ends that hold itself only when the person's message reaches it (a claim or a steer).
    Once its ledger is idle the message runs here, so without this the hold stayed until the owner
    retired the session. Returns the release thread (None when this backend forwarded no Stop for
    the chat): the call never waits for the owner, so the turn starts as fast as before. A release
    that fails while the owner may still hold is kept, and the next person turn tries again."""
    from tui_gateway import server
    key = str(session.get("session_key") or "")
    if not key:
        return None
    home = Path(home or session.get("profile_home") or server._hermes_home).resolve()
    slot = (str(home), key)
    with _stop_holds_lock:
        target = _stop_holds.pop(slot, None)
    if target is None:
        return None

    async def release() -> dict:
        endpoint = await asyncio.to_thread(discover_owner, home)
        async with connect_owner(home, endpoint) as client:
            return await client.rpc("session.release_stop_hold", session_id=target)

    def run() -> None:
        from hermes_cli.gateway_client import GatewayRPCError
        try:
            reply = asyncio.run(asyncio.wait_for(release(), timeout=RELEASE_TIMEOUT_S))
        except OwnerNotRunning:
            return  # no gateway serves the home: its hold went with it
        except GatewayRPCError as exc:
            # A refusal that will not change on a retry (an older owner without the verb, a chat it
            # no longer knows, a socket that may not control it) drops the entry; anything else keeps it.
            reason = exc.data.get("reason") or str(exc)
            if not exc.unknown_method and reason not in _RELEASE_FINAL_REFUSALS:
                _keep(slot, target)
            logger.info("owner stop-hold release for %s refused: %s", key, reason or exc)
            return
        except Exception as exc:  # health: allow BLE001 -- the owner may still hold: kept for the next turn
            _keep(slot, target)
            logger.info("owner stop-hold release for %s failed: %s", key, exc)
            return
        logger.info("owner stop-hold release for %s: released=%s", key,
                    reply.get("released") if isinstance(reply, dict) else reply)

    from agent.memory_provider import spawn_context_thread
    try:
        worker = spawn_context_thread(run, name=f"owner-release-hold-{key[:24]}")
        worker.start()
    except BaseException:
        _keep(slot, target)  # nothing was sent: the next person turn tries again
        raise
    return worker


def _remember_stop_hold(slot: tuple[str, str], target: str, *, unless_newer: bool = False) -> None:
    """Record *slot*'s owner target; ``unless_newer``: keep a record a newer Stop wrote meanwhile."""
    with _stop_holds_lock:
        if unless_newer and slot in _stop_holds:
            return
        _stop_holds[slot] = target
        _stop_holds.move_to_end(slot)
        while len(_stop_holds) > _STOP_HOLDS_MAX:
            _stop_holds.popitem(last=False)


def _keep(slot: tuple[str, str], target: str) -> None:
    """A failed release stays recorded, unless a newer Stop already recorded the chat again."""
    _remember_stop_hold(slot, target, unless_newer=True)
