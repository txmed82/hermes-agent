"""Pantheon's socket is on the legacy ``hermes serve`` backend while Bot Chat turns run on the gateway.

These tests reproduce the two phone bugs that lived in that hop (2026-12-26):
  * a mid-turn message typed on the phone was forwarded into the owner's FIFO as a queued turn and
    the phone was told ``status: queued`` ("Queued — it'll go once the current reply finishes")
    instead of steering the running turn; and
  * the Stop button's ``session.interrupt`` landed on the idle legacy record and answered
    ``interrupted`` while the gateway kept running its long tool loop for minutes.

Both use a stand-in owner session with a long tool loop: a real ``SessionAuthority`` + ledger whose
claimed turn is held by a fake agent that blocks until stopped. Only discovery/dial are replaced
(``owner_forward.discover_owner`` / ``connect_owner``), by an in-process client speaking to the real
``AuthorityConnection``.
"""
import asyncio
import time

import pytest

from gateway.session_authority import LiveSession, SessionAuthority, admission_row
from gateway.session_contract import SessionRef
from gateway.owner_identity import principal_subject
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle
from tests.gateway.test_busy_stop_steer_admissions import TurnAgent
from tests.tui_gateway.test_legacy_submit_forwards_to_owner import _OwnerClient, _legacy
from tui_gateway import server

ACTOR_IDENTITY = {"user_id": "desktop"}


def _owner(monkeypatch, db, key, epoch):
    from types import SimpleNamespace
    authority = SessionAuthority(SimpleNamespace(_draining=False), profile_id="owned", instance_id="gateway",
                                 epoch=epoch, persistence=storage_handle(db.scope.profile_dir))
    live = LiveSession(SimpleNamespace(platform=None, user_id="human"), "route")
    live.busy_input_mode = "steer"
    authority.sessions[key] = live
    monkeypatch.setattr(authority, "_schedule", lambda ref: None)

    from tui_gateway import owner_forward
    seen = []

    class _Client(_OwnerClient):
        async def rpc(self, method, **params):
            seen.append(method)
            return await super().rpc(method, **params)

    import contextlib

    clients = []

    @contextlib.asynccontextmanager
    async def connect(_home, endpoint):
        assert endpoint == "ready-owner"
        client = _Client(authority)
        clients.append(client)
        yield client

    monkeypatch.setattr(owner_forward, "discover_owner", lambda _home: "ready-owner")
    monkeypatch.setattr(owner_forward, "connect_owner", connect)
    return authority, live, seen, clients


def _long_tool_loop(db, authority, key, epoch, *, principal="desktop"):
    """A claimed turn whose fake agent runs a long tool loop (blocks until the Stop event)."""
    admitted, _ = db.admissions.admit(epoch=epoch, principal_id=principal, session_id=key,
                                      request_id="long-tool-loop", payload={"text": "run the long tool loop"})
    claimed = db.admissions.claim(epoch=epoch, session_id=key)
    assert claimed.admission_id == admitted.admission_id
    ref, live = SessionRef("owned", key), authority.sessions[key]
    row = admission_row(claimed)
    authority._stamp_claim(ref, live, row)
    agent = TurnAgent(_stop_event())
    authority.adopt_agent(key, row["generation"], agent)
    return row, agent


def _stop_event():
    return asyncio.Event()


def _serve_session(monkeypatch, tmp_path):
    db = open_persistence(profile_scope(home=tmp_path))
    sid, key, turns, emitted = _legacy(monkeypatch, db)
    seed_session(db, key, "test")
    monkeypatch.setattr(server, "_load_busy_input_mode", lambda: "steer")
    monkeypatch.setattr(server, "_session_compression_in_flight", lambda _session: False)
    return db, sid, key, turns, emitted


def test_mid_turn_prompt_on_the_legacy_backend_steers_the_owners_running_turn(monkeypatch, tmp_path):
    """The phone's mid-turn message reaches the running turn at its next tool boundary: the owner's
    ``session.steer`` accepts it and serve answers ``steered`` (never a "Queued" card, never a second
    queued turn behind the long tool loop)."""
    db, sid, key, turns, emitted = _serve_session(monkeypatch, tmp_path)
    try:
        epoch = db.runtime.begin_epoch(instance_id="gateway")
        authority, live, seen, clients = _owner(monkeypatch, db, key, epoch)
        row, agent = _long_tool_loop(db, authority, key, epoch)
        before = len(db.admissions.list(session_id=key, pending_only=False))

        started = time.monotonic()
        reply = server.handle_request({"id": "p", "method": "prompt.submit",
                                       "params": {"session_id": sid, "text": "also check the logs"}})
        elapsed = time.monotonic() - started

        assert "error" not in reply, reply
        assert reply["result"] == {"status": "steered"}
        assert "session.steer" in seen, seen
        assert agent.steers == [("also check the logs", None)]  # delivered into the running turn
        assert turns == []  # nothing ran on the legacy backend
        # No FIFO admission was minted for the steered message: only the long turn is in the ledger.
        assert len(db.admissions.list(session_id=key, pending_only=False)) == before
        assert elapsed < 2.0
        # The running turn's completion (matched by the steered generation) settles the phone's
        # bubble with an empty completion, so a client that never saw that turn's frames cannot
        # stay "working" forever.
        from tests.waiting import wait_until
        wait_until(lambda: len(clients) == 1, timeout=5)
        clients[0].write({"params": {"type": "message.complete", "execution_generation": row["generation"],
                                     "payload": {"text": "long turn done"}}})
        wait_until(lambda: any(e == "message.complete" and s == sid for e, s, _p in emitted), timeout=5)
        assert next(p for e, s, p in emitted if e == "message.complete" and s == sid) == {"text": ""}
    finally:
        server._sessions.pop(sid, None)
        db.close()


def test_steer_refused_by_the_owner_falls_back_to_the_fifo_queue(monkeypatch, tmp_path):
    """Steering is only skipped when the owner cannot take it: a running turn whose agent refuses the
    steer (``status: rejected``) queues the prompt in the owner FIFO instead — the phone gets the
    existing ``queued``/``forwarded`` answer and nothing is dropped."""
    db, sid, key, turns, emitted = _serve_session(monkeypatch, tmp_path)
    try:
        epoch = db.runtime.begin_epoch(instance_id="gateway")
        authority, live, seen, clients = _owner(monkeypatch, db, key, epoch)
        admitted, _ = db.admissions.admit(epoch=epoch, principal_id="desktop", session_id=key,
                                          request_id="long-tool-loop", payload={"text": "long"})
        claimed = db.admissions.claim(epoch=epoch, session_id=key)
        assert claimed.admission_id == admitted.admission_id
        ref = SessionRef("owned", key)
        row = admission_row(claimed)
        authority._stamp_claim(ref, live, row)
        agent = TurnAgent(_stop_event())
        agent.steer = lambda text, ticket=None: False  # the running turn refuses the steer
        authority.adopt_agent(key, row["generation"], agent)

        from tui_gateway import owner_forward

        async def no_relay(self, client, admission_id):
            return
        monkeypatch.setattr(owner_forward._Relay, "_relay", no_relay)

        reply = server.handle_request({"id": "p", "method": "prompt.submit",
                                       "params": {"session_id": sid, "text": "queued instead"}})

        assert "error" not in reply, reply
        assert reply["result"]["status"] == "queued" and reply["result"]["forwarded"] is True
        assert "session.steer" in seen and "prompt.submit" in seen
        queued = [r for r in db.admissions.list(session_id=key) if r.payload.get("text") == "queued instead"]
        assert len(queued) == 1 and queued[0].status == "queued"
        assert turns == []
    finally:
        server._sessions.pop(sid, None)
        db.close()


def test_stop_on_the_legacy_backend_interrupts_the_owners_long_tool_loop(monkeypatch, tmp_path):
    """Pressing Stop interrupts the gateway's running turn within about 2 seconds, cancels queued
    admissions the owner holds for it, and the legacy backend answers ``interrupted``."""
    db, sid, key, turns, emitted = _serve_session(monkeypatch, tmp_path)
    try:
        epoch = db.runtime.begin_epoch(instance_id="gateway")
        authority, live, seen, clients = _owner(monkeypatch, db, key, epoch)
        row, agent = _long_tool_loop(db, authority, key, epoch)
        actor_subject = principal_subject(ACTOR_IDENTITY)
        for i in (1, 2):
            db.admissions.admit(epoch=epoch, principal_id=actor_subject, session_id=key,
                                request_id=f"queued-{i}", payload={"text": f"queued message {i}"})

        started = time.monotonic()
        reply = server.handle_request({"id": "s", "method": "session.interrupt",
                                       "params": {"session_id": sid}})
        elapsed = time.monotonic() - started

        assert "error" not in reply, reply
        assert reply["result"]["status"] == "interrupted"
        assert "session.interrupt" in seen
        assert agent.interrupted is True  # the owner's running turn was stopped
        rows = {r.request_id: (r.status, r.outcome)
                for r in db.admissions.list(session_id=key, pending_only=False)}
        assert rows["queued-1"] == ("terminal", "cancelled")
        assert rows["queued-2"] == ("terminal", "cancelled")
        assert elapsed < 2.5, f"Stop took {elapsed:.2f}s to reach the owner"
        assert turns == []
    finally:
        server._sessions.pop(sid, None)
        db.close()


def test_stop_with_no_owner_work_stays_on_the_local_interrupt(monkeypatch, tmp_path):
    """An ordinary idle legacy chat must not dial the gateway for Stop: no ledger work means the
    owner-forwarding path is skipped."""
    db, sid, key, turns, emitted = _serve_session(monkeypatch, tmp_path)
    try:
        epoch = db.runtime.begin_epoch(instance_id="gateway")
        _authority, _live, seen, _clients = _owner(monkeypatch, db, key, epoch)

        reply = server.handle_request({"id": "s", "method": "session.interrupt",
                                       "params": {"session_id": sid}})

        assert "error" not in reply, reply
        assert reply["result"]["status"] == "interrupted"
        assert "session.interrupt" not in seen  # no owner dial for an idle local chat
    finally:
        server._sessions.pop(sid, None)
        db.close()
