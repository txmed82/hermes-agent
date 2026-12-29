"""After a Stop, the person's next message from a legacy-serve client ends the gateway owner's hold.

Pantheon's socket is on the legacy ``hermes serve`` backend; a Bot Chat's automation turns run on the
gateway owner. Pantheon's Stop reaches the owner (``owner_forward.forward_interrupt``), whose Stop
parks the chat (``LiveSession.stop_hold``): automation input is written as a note until the person's
next message. Once the owner's ledger is idle, that message runs on serve, so the owner never saw it
and the hold stayed. Every later teammate delivery and cron relay was then a silent note,
unanswered, until the owner retired the session (2026-12-28 live finding, LiveStopForeignTurnTest).

Real: the owner (``SessionAuthority`` with its FIFO drain, claim and the completion-note path), its
``AuthorityConnection`` dispatch, the shared SQLite ledger, and serve's ``session.interrupt`` /
``prompt.submit`` handlers with their ledger gate. Replaced: the owner's discovery and socket dial (an
in-process client that runs each call on the owner's loop, as the real socket does), the turn's model
work (an agent that blocks until stopped) and serve's own local turn body.
"""
import asyncio
import contextlib
from collections import OrderedDict
from types import SimpleNamespace

import pytest

from gateway.session_authority import LiveSession, SessionAuthority
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import storage_handle
from tests.gateway.test_busy_stop_steer_admissions import TurnAgent
from tests.tui_gateway.test_legacy_submit_forwards_to_owner import _legacy
from tests.waiting import async_wait_until
from tui_gateway import server


class _OwnerSocket:
    """``GatewayClient``'s surface over a real ``AuthorityConnection`` living on the owner's loop.

    Serve dials the owner from its own threads (``asyncio.run``); every call is handed to the owner
    loop and awaited from the caller's, like frames over the real websocket."""

    def __init__(self, authority, owner_loop):
        from gateway.session_controls import AuthorityConnection
        self.owner_loop, self.loop, self.events = owner_loop, asyncio.get_running_loop(), asyncio.Queue()
        self.conn = AuthorityConnection(authority, self, {"user_id": "desktop"})

    def write(self, frame):
        self.loop.call_soon_threadsafe(self.events.put_nowait, frame)
        return True

    def close(self):
        return None

    async def rpc(self, method, **params):
        frame = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
        reply = await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(self.conn.dispatch(frame), self.owner_loop))
        if "error" in reply:
            from hermes_cli.gateway_client import rpc_error
            raise rpc_error(reply["error"])
        return reply["result"]


def _gateway_owner(monkeypatch, db, key, epoch):
    runner = SimpleNamespace(_draining=False, config=SimpleNamespace(multiplex_profiles=False),
                             _adapter_for_source=lambda source: None)
    authority = SessionAuthority(runner, profile_id="owned", instance_id="gateway", epoch=epoch,
                                 persistence=storage_handle(db.scope.profile_dir))
    live = LiveSession(SimpleNamespace(platform=None, user_id="desktop"), "route")
    live.busy_input_mode = "queue"
    authority.sessions[key] = live
    owner_loop = asyncio.get_running_loop()
    from tui_gateway import owner_forward

    @contextlib.asynccontextmanager
    async def connect(_home, endpoint, **_kwargs):
        assert endpoint == "ready-owner"
        yield _OwnerSocket(authority, owner_loop)

    monkeypatch.setattr(owner_forward, "discover_owner", lambda _home: "ready-owner")
    monkeypatch.setattr(owner_forward, "connect_owner", connect)
    monkeypatch.setattr(owner_forward, "_stop_holds", OrderedDict(), raising=False)
    return authority, live


def _install_owner_turns(monkeypatch, authority, executed, agents):
    """Each owner turn goes through the real completion-note decision first (a held automation row
    is written as a note there), then blocks in a long tool loop until it is stopped."""
    from gateway import session_finite
    from gateway.session_completion_notes import note_if_unviewed

    async def execute(authority, ref, row):
        noted = await note_if_unviewed(authority, ref, row)
        if noted is not None:
            return noted
        agent = TurnAgent(asyncio.Event())
        agents.append(agent)
        authority.adopt_agent(ref.session_id, row["generation"], agent)
        executed.append(row["request_id"])
        await asyncio.wait_for(agent.stop.wait(), 10)
        return "stopped" if agent.interrupted else "done"
    monkeypatch.setattr(session_finite, "execute_finite_admission", execute)


def _teammate_delivery(authority, key, request_id, text):
    """A teammate's delivery admitted on the owner as producers do (automation, not a person)."""
    from gateway.session_contract import SessionRef
    route = authority.sessions[key].route
    authority.persistence.admissions.admit(
        epoch=authority.epoch, principal_id="automation:" + route, session_id=key, request_id=request_id,
        intent="queue", payload={"text": text, "local_automation_v1": {
            "identity": request_id, "owner": key, "route": route, "target": key}})
    authority._schedule_admitted(SessionRef("owned", key))


def _status(authority, key, request_id):
    row = authority.persistence.admissions.find(principal_id="automation:route", session_id=key,
                                                request_id=request_id)
    return (row.status, row.outcome) if row is not None else None


def _call(method, params):
    return asyncio.to_thread(server.handle_request, {"id": method, "method": method, "params": params})


@pytest.mark.asyncio
async def test_a_phone_message_after_stop_lets_the_next_teammate_delivery_run_as_a_turn(monkeypatch, tmp_path):
    db = open_persistence(profile_scope(home=tmp_path))
    sid, key, local_turns, _emitted = _legacy(monkeypatch, db)
    live, executed, agents = None, [], []
    try:
        seed_session(db, key, "test")
        epoch = db.runtime.begin_epoch(instance_id="gateway")
        authority, live = _gateway_owner(monkeypatch, db, key, epoch)
        _install_owner_turns(monkeypatch, authority, executed, agents)

        # 1. A teammate delivery starts a slow turn on the owner; the phone's Stop (on serve) ends it.
        _teammate_delivery(authority, key, "teammate-1", "SLOWTURN from a teammate")
        await async_wait_until(lambda: executed == ["teammate-1"], what="the teammate turn started")
        reply = await _call("session.interrupt", {"session_id": sid})
        assert reply.get("result", {}).get("status") == "interrupted", reply
        assert agents[0].interrupted is True
        assert live.stop_hold is True  # the owner's Stop parks the chat's automation
        await async_wait_until(lambda: (_status(authority, key, "teammate-1") or ("",))[0] == "terminal",
                               what="the stopped teammate turn settled")

        # 2. The phone sends a message. The owner's ledger is idle, so it runs on serve.
        reply = await _call("prompt.submit", {"session_id": sid, "text": "PHONEHELLO what happened?"})
        assert reply.get("result", {}).get("status") == "streaming", reply
        assert local_turns == [sid]
        await async_wait_until(lambda: live.stop_hold is False,
                               what="the person's turn on serve ended the owner's Stop hold")

        # 3. A second teammate delivery runs as a turn, not as a silent note.
        _teammate_delivery(authority, key, "teammate-2", "SLOWTURN again")
        await async_wait_until(lambda: "teammate-2" in executed
                               or (_status(authority, key, "teammate-2") or ("",))[0] == "terminal",
                               what="the second delivery was taken up")
        assert executed == ["teammate-1", "teammate-2"], "the delivery after the phone message was noted, not answered"
        agents[1].stop.set()
        await async_wait_until(lambda: _status(authority, key, "teammate-2") == ("terminal", "completed"))
    finally:
        for agent in agents:
            agent.stop.set()
        if live is not None and live.task is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(live.task, 5)
        server._sessions.pop(sid, None)
        db.close()


@pytest.mark.asyncio
async def test_a_teammate_turn_on_serve_does_not_end_the_hold(monkeypatch, tmp_path):
    """Only a person's message ends the hold: a relay delivery that serve runs itself (it carries a
    turn author) leaves the chat parked, and its Stop record stays for the person's next message."""
    db = open_persistence(profile_scope(home=tmp_path))
    sid, key, local_turns, _emitted = _legacy(monkeypatch, db)
    live, executed, agents = None, [], []
    try:
        seed_session(db, key, "test")
        epoch = db.runtime.begin_epoch(instance_id="gateway")
        authority, live = _gateway_owner(monkeypatch, db, key, epoch)
        _install_owner_turns(monkeypatch, authority, executed, agents)
        _teammate_delivery(authority, key, "teammate-1", "SLOWTURN from a teammate")
        await async_wait_until(lambda: executed == ["teammate-1"])
        await _call("session.interrupt", {"session_id": sid})
        await async_wait_until(lambda: (_status(authority, key, "teammate-1") or ("",))[0] == "terminal")
        assert live.stop_hold is True

        from bots.relay import DeliveryAuthor, delivery_turn_author
        author = DeliveryAuthor(delivery_turn_author("seldinger", "@seldinger"))
        reply = await _call("prompt.submit", {"session_id": sid, "text": "a relayed teammate message",
                                              "_turn_author": author})
        assert reply.get("result", {}).get("status") == "streaming", reply
        from tui_gateway import owner_forward
        assert list(owner_forward._stop_holds.values()) == [key]  # kept for the person's message
        await asyncio.sleep(0.2)
        assert live.stop_hold is True
    finally:
        for agent in agents:
            agent.stop.set()
        if live is not None and live.task is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(live.task, 5)
        server._sessions.pop(sid, None)
        db.close()


@pytest.mark.asyncio
async def test_release_answers_a_session_that_is_not_live_without_restoring_it(monkeypatch, tmp_path):
    """The verb never brings a retired conversation back: nothing is held off a live session."""
    db = open_persistence(profile_scope(home=tmp_path))
    try:
        seed_session(db, "gone", "test")
        epoch = db.runtime.begin_epoch(instance_id="gateway")
        authority, _live = _gateway_owner(monkeypatch, db, "other", epoch)
        socket = _OwnerSocket(authority, asyncio.get_running_loop())
        assert await socket.rpc("session.release_stop_hold", session_id="gone") == {
            "session_id": "gone", "released": False}
        assert "gone" not in authority.sessions
        authority.sessions["other"].stop_hold = True
        assert await socket.rpc("session.release_stop_hold", session_id="other") == {
            "session_id": "other", "released": True}
        assert authority.sessions["other"].stop_hold is False
    finally:
        db.close()


def _failing_owner(monkeypatch, failure):
    from tui_gateway import owner_forward

    @contextlib.asynccontextmanager
    async def connect(_home, _endpoint, **_kwargs):
        class _Refusing:
            async def rpc(self, method, **params):
                raise failure
        yield _Refusing()

    def discover(_home):
        if isinstance(failure, owner_forward.OwnerNotRunning):
            raise failure
        return "ready-owner"
    monkeypatch.setattr(owner_forward, "discover_owner", discover)
    monkeypatch.setattr(owner_forward, "connect_owner", connect)
    monkeypatch.setattr(owner_forward, "_stop_holds", OrderedDict())
    return owner_forward


@pytest.mark.parametrize("failure, kept", [
    (OSError("owner socket reset"), True),  # the owner may still hold: the next person turn retries
    ("runtime_draining", True),
    ("unknown_method", False),  # an owner that predates the verb: a retry only repeats the refusal
    ("not_found", False),
    ("not_running", False),  # no gateway serves the home: its hold went with it
])
def test_a_failed_release_is_kept_only_while_a_retry_can_help(monkeypatch, tmp_path, failure, kept):
    from hermes_cli.gateway_client import rpc_error
    from tui_gateway import owner_forward
    if failure == "not_running":
        failure = owner_forward.OwnerNotRunning("the gateway that owns it is stopped")
    elif isinstance(failure, str):
        code = -32601 if failure == "unknown_method" else 4001
        failure = rpc_error({"code": code, "message": failure, "data": {"reason": failure}})
    forward = _failing_owner(monkeypatch, failure)
    slot = (str(tmp_path.resolve()), "chat")
    forward._remember_stop_hold(slot, "owner-chat")
    worker = forward.release_stop_hold({"session_key": "chat", "profile_home": str(tmp_path)})
    assert worker is not None
    worker.join(timeout=10)
    assert (slot in forward._stop_holds) is kept
    if kept:
        assert forward._stop_holds[slot] == "owner-chat"


def test_no_release_is_sent_for_a_chat_whose_stop_this_backend_never_forwarded(monkeypatch, tmp_path):
    forward = _failing_owner(monkeypatch, AssertionError("dialled the owner"))
    assert forward.release_stop_hold({"session_key": "chat", "profile_home": str(tmp_path)}) is None


def test_the_stop_record_is_bounded_oldest_first(monkeypatch, tmp_path):
    forward = _failing_owner(monkeypatch, AssertionError("unused"))
    monkeypatch.setattr(forward, "_STOP_HOLDS_MAX", 3)
    for i in range(5):
        forward._remember_stop_hold(("home", f"chat-{i}"), f"owner-{i}")
    assert list(forward._stop_holds) == [("home", "chat-2"), ("home", "chat-3"), ("home", "chat-4")]


@pytest.mark.asyncio
@pytest.mark.parametrize("live_here", [True, False])
async def test_release_needs_control_of_the_session(monkeypatch, tmp_path, live_here):
    """A socket that may not control the chat is refused whether or not the chat is live here, and a
    held chat stays held."""
    from gateway.session_contract import SessionActor, SessionRef
    from gateway.session_stop_hold import release_stop_hold
    from persistence.core.errors import AuthorityRefusal
    db = open_persistence(profile_scope(home=tmp_path))
    try:
        seed_session(db, "chat", "test")
        epoch = db.runtime.begin_epoch(instance_id="gateway")
        authority, live = _gateway_owner(monkeypatch, db, "chat" if live_here else "other", epoch)
        live.stop_hold = True
        viewer = SessionActor("desktop", "owned", frozenset({"session:submit"}), "cli")
        connection = SimpleNamespace(authority=authority, actor=viewer)
        with pytest.raises(AuthorityRefusal, match="permission_denied"):
            await release_stop_hold(connection, SessionRef("owned", "chat"), {"session_id": "chat"})
        assert live.stop_hold is True
    finally:
        db.close()


def test_a_stop_whose_answer_was_lost_is_still_recorded(monkeypatch, tmp_path):
    """The owner may hold the chat once the interrupt was sent, even when its answer never arrives:
    the Stop is recorded anyway (serve falls back to its local interrupt), so the person's next turn
    still ends the hold."""
    from tui_gateway import owner_forward

    @contextlib.asynccontextmanager
    async def connect(_home, _endpoint, **_kwargs):
        class _LosesTheAnswer:
            async def rpc(self, method, **params):
                if method == "session.resume":
                    return {"session_id": "owner-chat", "running": True, "execution_generation": 4}
                raise OSError("owner socket reset after the interrupt was sent")
        yield _LosesTheAnswer()
    monkeypatch.setattr(owner_forward, "discover_owner", lambda _home: "ready-owner")
    monkeypatch.setattr(owner_forward, "connect_owner", connect)
    monkeypatch.setattr(owner_forward, "_stop_holds", OrderedDict())
    monkeypatch.setattr(server, "_canonical_ledger_pending", lambda _session: ("started", False))
    session = {"session_key": "chat", "profile_home": str(tmp_path)}
    assert owner_forward.forward_interrupt(session) is False
    assert dict(owner_forward._stop_holds) == {(str(tmp_path.resolve()), "chat"): "owner-chat"}


def test_a_release_that_could_not_start_is_kept(monkeypatch, tmp_path):
    forward = _failing_owner(monkeypatch, AssertionError("unused"))
    slot = (str(tmp_path.resolve()), "chat")
    forward._remember_stop_hold(slot, "owner-chat")

    def no_threads(*_a, **_k):
        raise RuntimeError("can't start new thread")
    monkeypatch.setattr("agent.memory_provider.spawn_context_thread", no_threads)
    with pytest.raises(RuntimeError):
        forward.release_stop_hold({"session_key": "chat", "profile_home": str(tmp_path)})
    assert forward._stop_holds[slot] == "owner-chat"


def test_a_kept_release_never_overwrites_a_newer_stop(monkeypatch, tmp_path):
    forward = _failing_owner(monkeypatch, AssertionError("unused"))
    slot = (str(tmp_path.resolve()), "chat")
    forward._remember_stop_hold(slot, "newer-owner-chat")
    forward._keep(slot, "older-owner-chat")
    assert forward._stop_holds[slot] == "newer-owner-chat"
