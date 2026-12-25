"""Pantheon's legacy slash RPC must report what the live agent actually did."""
from types import SimpleNamespace

import pytest

from hermes_cli.model_switch import ModelSwitchResult
from tests.fixtures.storage_seed import seed_session
from tests.tui_gateway.test_auto_continue import _session, marker_home, turn_env
from tui_gateway import server, server_requests
from tui_gateway.transport import bind_transport, reset_transport

SID = "synthetic-model-switch"
COMMAND = "model candidate/model --provider candidate-provider"
OLD = ("old/model", "old-provider")
NEW = ("candidate/model", "candidate-provider")


def _request(method, **params):
    return server.handle_request({"id": "test", "method": method, "params": {"session_id": SID, **params}})


@pytest.fixture
def chat(monkeypatch, tmp_path):
    from persistence_assembly import open_persistence, profile_scope

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("model: {default: old/model, provider: old-provider}\n")
    store = open_persistence(profile_scope(home=tmp_path))
    seed_session(store, SID, "desktop", model=OLD[0])
    agent = SimpleNamespace(
        session_id=SID, model=OLD[0], provider=OLD[1], api_mode="chat_completions",
        base_url="", api_key="", _session_db=store, clear_interrupt=lambda: None,
        context_compressor=SimpleNamespace(last_prompt_tokens=370_000),
    )
    calls, events = [], []

    def switch_model(*, new_model, new_provider, **kwargs):
        if agent.reject_switch:
            raise RuntimeError("synthetic client initialization refusal")
        agent.model, agent.provider = new_model, new_provider

    def run_conversation(prompt, **kwargs):
        calls.append((prompt, agent.model, agent.provider))
        return {"final_response": "pong", "messages": []}

    agent.reject_switch = False
    agent.switch_model = switch_model
    agent.run_conversation = run_conversation

    class Worker:
        def run(self, command):
            return "✓ Model switched to candidate/model"

        def pop_seed(self):
            return ""

    record = _session(agent, session_key=SID)
    monkeypatch.setitem(server._sessions, SID, record)
    monkeypatch.setattr(server, "_slash_worker_for", lambda *args: (Worker(), None))
    monkeypatch.setattr(server, "_emit", lambda event, sid, payload=None: events.append((event, payload)))
    monkeypatch.setattr("hermes_cli.model_switch.switch_model", lambda **kwargs: ModelSwitchResult(
        success=True, new_model=kwargs["raw_input"], target_provider=kwargs["explicit_provider"],
        api_mode="chat_completions"))
    monkeypatch.setattr("hermes_cli.model_switch.persist_model_selection",
                        lambda *args: pytest.fail("session-only pick rewrote the profile default"))
    try:
        yield record, store, calls, events
    finally:
        store.close()


class PantheonPeer:
    """Respond with the exact clarify response shape used by ChatController.answerClarify."""

    def __init__(self, answer):
        self.answer = answer
        self.questions = []

    def write(self, obj: dict) -> bool:
        if obj.get("method") == "clarify":
            question, = obj["params"]["questions"]
            self.questions.append(question["question"])
            result = {"answers": {question["qid"]: self.answer}} if self.answer else {}
            assert server_requests.resolve_response({"id": obj["id"], "result": result}, self)
        return True

    def close(self):
        pass

    def switch(self, command=COMMAND):
        token = bind_transport(self)
        server_requests.advertise(self, True)
        try:
            return _request("slash.exec", command=command)
        finally:
            server_requests.forget(self)
            reset_transport(token)


@pytest.mark.usefixtures("turn_env")
def test_confirmed_slash_model_matches_header_store_and_next_turn(chat):
    record, store, calls, events = chat
    peer = PantheonPeer("Switch anyway")
    response = peer.switch()
    assert peer.questions and "LARGE CONTEXT MODEL SWITCH" in peer.questions[0], response
    assert "Model switched" in response["result"]["output"]
    header = _request("config.get", key="provider")["result"]
    assert (header["model"], header["provider"]) == NEW
    assert any(kind == "session.info" and (info["model"], info["provider"]) == NEW for kind, info in events)
    persisted = store.sessions.get(SID).model_config
    assert (persisted["model"], persisted["provider"]) == NEW
    record["running"] = True
    server._run_prompt_submit("next", SID, record, "ping")
    assert calls == [("ping", *NEW)]


def test_global_slash_pick_still_updates_the_profile_default(chat, monkeypatch):
    saved = []
    monkeypatch.setattr("hermes_cli.model_switch.persist_model_selection", saved.append)
    response = PantheonPeer("Switch anyway").switch(COMMAND + " --global")
    assert "Saved as the profile default" in response["result"]["output"]
    pick, = saved
    assert (pick.new_model, pick.target_provider) == NEW


def test_idle_local_prebuild_global_pick_does_not_wait_for_a_prompt(chat, monkeypatch):
    record, _, _, _ = chat
    agent = record.pop("agent")
    saved = []
    monkeypatch.setattr(server, "_start_agent_build", lambda sid, session: session.update(agent=agent))
    monkeypatch.setattr(server, "_wait_agent", lambda *args: None)
    monkeypatch.setattr("hermes_cli.model_switch.persist_model_selection", saved.append)
    response = PantheonPeer("Switch anyway").switch(COMMAND + " --global")
    assert "Saved as the profile default" in response["result"]["output"]
    assert len(saved) == 1
    assert (agent.model, agent.provider) == NEW


def test_cancel_does_not_report_success_or_switch(chat):
    record, store, _, _ = chat
    response = PantheonPeer(None).switch()
    assert "cancelled" in response["result"]["output"].lower()
    assert store.sessions.get(SID).model == OLD[0]
    assert (record["agent"].model, record["agent"].provider) == OLD
    assert "pending_model_switch" not in record


def test_confirmed_runtime_refusal_is_not_success(chat):
    record, store, _, _ = chat
    record["agent"].reject_switch = True
    response = PantheonPeer("Switch anyway").switch()
    assert "synthetic client initialization refusal" in response["error"]["message"]
    assert "result" not in response
    assert store.sessions.get(SID).model == OLD[0]
    assert (record["agent"].model, record["agent"].provider) == OLD


@pytest.mark.usefixtures("turn_env")
def test_isolated_pick_waits_for_the_turn_that_actually_carried_it(chat, monkeypatch):
    from tui_gateway.compute_host import ComputeHost

    child, store, calls, _ = chat
    parent = _session(SimpleNamespace(model=OLD[0], provider=OLD[1]), session_key=SID, running=True,
                      _compute_host_active=True)
    server._sessions[SID] = parent
    done = []

    class Supervisor:
        def submit_turn(self, frame, *, on_complete):
            done.append((frame, on_complete))

    monkeypatch.setattr(server, "_get_compute_host_supervisor", lambda *args: Supervisor())
    server._submit_prompt_to_compute_host("earlier", SID, parent, "earlier prompt")
    assert done[0][0]["pending_model_switch"] is None

    # Pantheon can pick on message.complete, before either session.info or turn.end.
    monkeypatch.setattr(server, "write_json", lambda *args: True)
    parent["_metadata_mirror"] = {"usage": {"context_max": 500_000}}
    server._relay_compute_host_rpc({"method": "event", "params": {"type": "message.complete", "session_id": SID,
        "payload": {"status": "complete", "usage": {"model": OLD[0], "context_used": 370_000}}}})
    assert parent["_metadata_mirror"]["usage"]["context_max"] == 500_000

    peer = PantheonPeer("Switch anyway")
    response = peer.switch()
    assert peer.questions and "LARGE CONTEXT MODEL SWITCH" in peer.questions[0], response
    assert "queued for the next turn" in response["result"]["output"]
    header = _request("config.get", key="provider")["result"]
    assert (header["model"], header["provider"]) == OLD
    assert store.sessions.get(SID).model == OLD[0]

    done[0][1]({"type": "turn.end"})
    server._submit_prompt_to_compute_host("next", SID, parent, "ping")
    frame, settle = done[1]
    assert frame["pending_model_switch"]["confirm_expensive_model"] is True
    server._sessions[SID] = child
    host = ComputeHost(stdout=None, heartbeat_secs=0)
    assert host._ensure_server_session(server, frame) is child
    child["running"] = True
    server._run_prompt_submit("next", SID, child, frame["text"])
    assert calls == [("ping", *NEW)]
    persisted = store.sessions.get(SID).model_config
    assert (persisted["model"], persisted["provider"]) == NEW
    server._sessions[SID] = parent
    settle({"type": "turn.end", "session_info": server._session_info(child["agent"], child)})
    header = _request("config.get", key="provider")["result"]
    assert (header["model"], header["provider"]) == NEW
    assert "pending_model_switch" not in parent


def test_compute_completion_with_zero_context_clears_previous_occupancy(chat):
    session, _, _, _ = chat
    session["_compute_host_active"] = True
    session["_metadata_mirror"] = {"usage": {"context_used": 370_000, "context_max": 500_000}}
    server._mirror_compute_host_event({"type": "message.complete", "session_id": SID,
                                       "payload": {"usage": {"context_used": 0}}})
    assert session["_metadata_mirror"]["usage"] == {"context_used": 0, "context_max": 500_000}


def test_compute_first_completion_keeps_reported_context_window(chat):
    session, _, _, _ = chat
    session["_compute_host_active"] = True
    server._mirror_compute_host_event({"type": "message.complete", "session_id": SID, "payload": {
        "usage": {"context_used": 370_000.0, "context_max": 600_000, "context_source": "provider_usage"}}})
    assert session["_metadata_mirror"]["usage"] == {
        "context_used": 370_000, "context_max": 600_000, "context_source": "provider_usage"}
