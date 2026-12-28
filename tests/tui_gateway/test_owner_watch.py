"""A legacy ``hermes serve`` session shows the turns its gateway owner runs, so Stop is offered for them.

Pantheon's socket is on the legacy backend while a Bot Chat's automation turns (a cron relay, a
teammate's bot_relay delivery, a background-process completion wake-up) run on the gateway's ledger.
Before the owner watch the phone saw none of those turns' frames: its chat read idle, so no Stop
button, although ``session.interrupt`` on serve already reached the owner (2026-12-28).

The owner is a real ``SessionAuthority`` + ledger reached through an in-process client speaking to
the real ``AuthorityConnection`` (only ``owner_forward.discover_owner`` / ``connect_owner`` are replaced).
"""
import contextlib
import time

from tests.tui_gateway.test_legacy_stop_and_steer_forward import _long_tool_loop, _owner, _serve_session
from tests.waiting import wait_until
from tui_gateway import owner_watch, server


def _fast(monkeypatch):
    monkeypatch.setattr(owner_watch, "WATCH_POLL_S", 0.05)
    monkeypatch.setattr(owner_watch, "WATCH_RETRY_S", 0.05)


def _track_close(monkeypatch):
    """Mark each owner client ``closed`` when its connection ends."""
    from tui_gateway import owner_forward
    inner = owner_forward.connect_owner

    @contextlib.asynccontextmanager
    async def connect(home, endpoint):
        async with inner(home, endpoint) as client:
            client.closed = False
            try:
                yield client
            finally:
                client.closed = True
    monkeypatch.setattr(owner_forward, "connect_owner", connect)


def _resume(key):
    reply = server.handle_request({"id": "r", "method": "session.resume", "params": {"session_id": key}})
    assert "error" not in reply, reply
    return reply["result"]["session_id"]


def _events(emitted, sid, event):
    return [p for e, s, p in emitted if e == event and s == sid]


def _finish(sid):
    session = server._sessions.get(sid)
    if session is not None:
        session["_finalized"] = True  # ends the watch thread
        wait_until(lambda: session.get("_owner_watch") is None, timeout=5)


def test_a_turn_the_owner_is_running_shows_on_the_legacy_client_and_ends_there(monkeypatch, tmp_path):
    """The phone opens a chat while the gateway runs a teammate delivery in it: the client gets the
    turn's start (it shows Stop) and, when the owner finishes, the completion, once each."""
    _fast(monkeypatch)
    db, sid, key, turns, emitted = _serve_session(monkeypatch, tmp_path)
    try:
        epoch = db.runtime.begin_epoch(instance_id="gateway")
        authority, _live, _seen, clients = _owner(monkeypatch, db, key, epoch)
        row, _agent = _long_tool_loop(db, authority, key, epoch, principal="bot")

        assert _resume(key) == sid
        wait_until(lambda: _events(emitted, sid, "message.start"), timeout=5)
        assert _events(emitted, sid, "message.start") == [{}]
        assert turns == []  # nothing ran on the legacy backend

        frame = {"params": {"type": "message.complete", "session_id": key,
                            "execution_generation": row["generation"], "payload": {"text": "delivery answered"}}}
        clients[-1].write(frame)
        clients[-1].write(frame)  # a re-sent frame of the same claim is not a second completion
        wait_until(lambda: _events(emitted, sid, "message.complete"), timeout=5)
        time.sleep(0.3)
        assert _events(emitted, sid, "message.complete") == [{"text": "delivery answered"}]
    finally:
        _finish(sid)
        server._sessions.pop(sid, None)
        db.close()


def test_an_idle_bot_chat_is_not_held_on_the_owner_until_work_arrives(monkeypatch, tmp_path):
    """An idle Bot Chat costs a ledger read, not an owner attachment (the owner's retirement, and with it
    the end of a Stop's automation hold, keeps its timing). A turn the owner starts later, such as a
    cron relay, attaches the watch and shows on the client; once the work is over it detaches."""
    _fast(monkeypatch)
    db, sid, key, _turns, emitted = _serve_session(monkeypatch, tmp_path)
    try:
        db.sessions.set_title(key, "Bot Chat")
        epoch = db.runtime.begin_epoch(instance_id="gateway")
        authority, _live, _seen, clients = _owner(monkeypatch, db, key, epoch)
        _track_close(monkeypatch)

        assert _resume(key) == sid
        time.sleep(0.4)
        assert server._sessions[sid].get("_owner_watch") is not None  # watching the ledger
        assert clients == [] and _events(emitted, sid, "message.start") == []

        row, _agent = _long_tool_loop(db, authority, key, epoch, principal="cron")
        wait_until(lambda: _events(emitted, sid, "message.start"), timeout=5)
        assert len(clients) == 1

        db.admissions.settle(epoch=epoch, admission_id=row["admission_id"], generation=row["generation"],
                             outcome="completed")
        clients[-1].write({"params": {"type": "message.complete", "session_id": key,
                                      "execution_generation": row["generation"], "payload": {"text": "report"}}})
        wait_until(lambda: _events(emitted, sid, "message.complete") == [{"text": "report"}], timeout=5)
        # Work over: the attachment ends (the watch keeps reading the ledger, no new client dials).
        wait_until(lambda: clients[-1].closed, timeout=5)
        time.sleep(0.3)
        assert len(clients) == 1
    finally:
        _finish(sid)
        server._sessions.pop(sid, None)
        db.close()


def test_only_the_open_claims_own_completion_ends_the_turn_on_the_client(monkeypatch, tmp_path):
    """While a delivery runs, the owner may publish a completion that is not that turn's: a queued
    admission cancelled or refused (no claim generation), or another claim. Neither may mark the chat
    idle under the running turn, or the phone drops Stop while it still runs."""
    _fast(monkeypatch)
    db, sid, key, _turns, emitted = _serve_session(monkeypatch, tmp_path)
    try:
        epoch = db.runtime.begin_epoch(instance_id="gateway")
        authority, _live, _seen, clients = _owner(monkeypatch, db, key, epoch)
        row, _agent = _long_tool_loop(db, authority, key, epoch, principal="bot")
        assert _resume(key) == sid
        wait_until(lambda: _events(emitted, sid, "message.start"), timeout=5)

        for stray in (None, row["generation"] + 1):
            clients[-1].write({"params": {"type": "message.complete", "session_id": key,
                                          "execution_generation": stray, "payload": {"text": ""}}})
        time.sleep(0.3)
        assert _events(emitted, sid, "message.complete") == []
        clients[-1].write({"params": {"type": "message.complete", "session_id": key,
                                      "execution_generation": row["generation"], "payload": {"text": "done"}}})
        wait_until(lambda: _events(emitted, sid, "message.complete") == [{"text": "done"}], timeout=5)
    finally:
        _finish(sid)
        server._sessions.pop(sid, None)
        db.close()


def test_a_turn_the_ledger_ended_without_a_completion_frame_is_settled_and_detached(monkeypatch, tmp_path):
    """The owner settled the turn but its completion frame never reached the watch: once the ledger is
    idle the client gets an empty completion (it re-reads the transcript) and the watch detaches."""
    _fast(monkeypatch)
    db, sid, key, _turns, emitted = _serve_session(monkeypatch, tmp_path)
    try:
        db.sessions.set_title(key, "Bot Chat")
        epoch = db.runtime.begin_epoch(instance_id="gateway")
        authority, _live, _seen, clients = _owner(monkeypatch, db, key, epoch)
        _track_close(monkeypatch)
        row, _agent = _long_tool_loop(db, authority, key, epoch, principal="bot")
        assert _resume(key) == sid
        wait_until(lambda: _events(emitted, sid, "message.start"), timeout=5)

        db.admissions.settle(epoch=epoch, admission_id=row["admission_id"], generation=row["generation"],
                             outcome="interrupted")
        wait_until(lambda: _events(emitted, sid, "message.complete") == [{"text": ""}], timeout=5)
        wait_until(lambda: clients[-1].closed, timeout=5)
    finally:
        _finish(sid)
        server._sessions.pop(sid, None)
        db.close()


def test_an_unreadable_ledger_neither_ends_the_running_turn_nor_detaches(monkeypatch, tmp_path):
    """A store read that fails for a moment (a lock, an open error) is not "idle": the running turn
    stays running on the client and the watch stays attached until a read says otherwise."""
    _fast(monkeypatch)
    db, sid, key, _turns, emitted = _serve_session(monkeypatch, tmp_path)
    try:
        epoch = db.runtime.begin_epoch(instance_id="gateway")
        authority, _live, _seen, clients = _owner(monkeypatch, db, key, epoch)
        _track_close(monkeypatch)
        _row, _agent = _long_tool_loop(db, authority, key, epoch, principal="bot")
        assert _resume(key) == sid
        wait_until(lambda: _events(emitted, sid, "message.start"), timeout=5)

        monkeypatch.setattr(owner_watch._Watch, "_running", lambda self: None)
        time.sleep(0.4)
        assert _events(emitted, sid, "message.complete") == []
        assert clients[-1].closed is False
    finally:
        _finish(sid)
        server._sessions.pop(sid, None)
        db.close()


def test_queued_work_does_not_attach_until_it_starts(monkeypatch, tmp_path):
    """A queued admission (one parked behind a Stop's hold, or about to start) is not a running turn: the
    watch attaches only when the owner claims it."""
    _fast(monkeypatch)
    db, sid, key, _turns, emitted = _serve_session(monkeypatch, tmp_path)
    try:
        db.sessions.set_title(key, "Bot Chat")
        epoch = db.runtime.begin_epoch(instance_id="gateway")
        authority, _live, _seen, clients = _owner(monkeypatch, db, key, epoch)
        db.admissions.admit(epoch=epoch, principal_id="bot", session_id=key, request_id="queued-only",
                            payload={"text": "waiting"})
        assert _resume(key) == sid
        time.sleep(0.4)
        assert clients == [] and _events(emitted, sid, "message.start") == []

        claimed = db.admissions.claim(epoch=epoch, session_id=key)
        from gateway.session_authority import admission_row
        from gateway.session_contract import SessionRef
        authority._stamp_claim(SessionRef("owned", key), authority.sessions[key], admission_row(claimed))
        wait_until(lambda: _events(emitted, sid, "message.start"), timeout=5)
        assert len(clients) == 1
    finally:
        _finish(sid)
        server._sessions.pop(sid, None)
        db.close()


def test_a_chat_the_gateway_runs_nothing_for_gets_no_watch(monkeypatch, tmp_path):
    """An ordinary chat with an idle ledger is not watched at all: no thread keeps reading it."""
    _fast(monkeypatch)
    db, sid, key, _turns, emitted = _serve_session(monkeypatch, tmp_path)
    try:
        epoch = db.runtime.begin_epoch(instance_id="gateway")
        _authority, _live, _seen, clients = _owner(monkeypatch, db, key, epoch)
        assert _resume(key) == sid
        wait_until(lambda: server._sessions[sid].get("_owner_watch") is None, timeout=5)
        assert clients == [] and _events(emitted, sid, "message.start") == []
    finally:
        server._sessions.pop(sid, None)
        db.close()


def test_the_watch_and_a_forwarded_prompts_relay_send_each_owner_frame_once():
    """Both relays see the owner's frames for a forwarded or steered turn; the client gets them once."""
    session = {}
    assert owner_watch.first_relay(session, 7, "message.complete") is True
    assert owner_watch.first_relay(session, 7, "message.complete") is False
    assert owner_watch.first_relay(session, 7, "message.start") is True
    assert owner_watch.first_relay(session, 8, "message.complete") is True
    assert owner_watch.first_relay(session, None, "message.complete") is True  # no claim: never deduplicated
    assert owner_watch.first_relay(session, None, "message.complete") is True
