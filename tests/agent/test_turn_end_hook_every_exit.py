"""``on_session_end`` fires once per turn, whatever ended it.

A provider that refuses the request returns from ``run_conversation`` before ``finalize_turn``, the hook's
only fire site, so a notifier plugin never learned that the turn had failed.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch

import pytest

from persistence_assembly import open_persistence, profile_scope


class _Provider(BaseHTTPRequestHandler):
    status = 200

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode())
        if type(self).status != 200:
            body = json.dumps({"error": {"message": "refused", "type": "invalid_request_error"}}).encode()
            self.send_response(type(self).status)
        elif req.get("stream") is True:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for delta, finish in (({"role": "assistant", "content": "ANSWER"}, None), ({}, "stop")):
                chunk = {"id": "m", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            return
        else:
            body = json.dumps({
                "id": "m", "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ANSWER"}, "finish_reason": "stop"}],
            }).encode()
            self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a, **kw):
        pass


@pytest.fixture()
def turn(tmp_path, monkeypatch):
    """``turn(status)`` -> (agent, run, ends): one real agent against a local provider answering *status*."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    srv = HTTPServer(("127.0.0.1", 0), _Provider)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    store = open_persistence(profile_scope(home=tmp_path))
    ends: list = []

    def hooks(name, **kw):
        if name == "on_session_end":
            ends.append(kw)
        return []

    from run_agent import AIAgent
    agent = AIAgent(
        api_key="test-key", base_url=f"http://127.0.0.1:{srv.server_address[1]}/v1", provider="openai-compat",
        model="test-model", max_iterations=4, enabled_toolsets=[], quiet_mode=True, skip_context_files=True,
        skip_memory=True, save_trajectories=False, platform="desktop", session_db=store, persistence=store,
        session_id="s-end")

    def run(status=200):
        _Provider.status = status
        with patch("hermes_cli.lifecycle.invoke_hook", side_effect=hooks):
            return agent.run_conversation("hi", conversation_history=[], task_id="t")

    yield agent, run, ends
    _Provider.status = 200
    store.close()
    srv.shutdown()


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_a_refused_request_ends_the_turn_for_plugins_too(turn, status):
    _, run, ends = turn
    result = run(status)
    assert result["error"] and not result.get("completed")
    (end,) = ends
    assert (end["failed"], end["completed"], end["interrupted"]) == (True, False, False)
    assert end["turn_id"] == result["turn_id"] and end["session_id"] == "s-end" and end["platform"] == "desktop"
    assert "refused" not in json.dumps(end, default=str), "identifiers and outcome only, no provider text"


def test_a_turn_put_off_without_failing_is_not_reported_as_failed(turn):
    """``_compression_deferred_result``: an error text for the user, ``failed=False``, returned before finalize."""
    from agent.conversation_loop import _compression_deferred_result
    agent, run, ends = turn
    with patch("agent.conversation_loop._run_api_retry_loop",
               side_effect=lambda a, s: _compression_deferred_result(a, s.messages, 0)):
        result = run()
    assert result["error"] and result["failed"] is False and result["compression_deferred"]
    (end,) = ends
    assert (end["failed"], end["completed"], end["interrupted"]) == (False, False, False)
    assert end["turn_exit_reason"] != "error"


def test_an_answered_turn_is_announced_once(turn):
    _, run, ends = turn
    assert run()["final_response"] == "ANSWER"
    (end,) = ends
    assert (end["failed"], end["completed"], end["interrupted"]) == (False, True, False)


def test_a_turn_id_reserved_before_the_run_is_announced(turn):
    """``AIAgent.run_conversation`` reserves the id (``_relay_pending_turn_id``) before the loop binds it."""
    from agent import conversation_loop
    agent, run, ends = turn
    bind = conversation_loop.build_turn_context

    def bind_the_same_id(a, *args, **kw):
        a._current_turn_id = a._relay_pending_turn_id = "reserved-1"
        return bind(a, *args, **kw)

    agent._current_turn_id = "reserved-1"
    with patch("agent.conversation_loop.build_turn_context", side_effect=bind_the_same_id):
        run(401)
    assert [(e["turn_id"], e["failed"]) for e in ends] == [("reserved-1", True)]


def test_every_turn_of_a_kept_agent_gets_its_own(turn):
    _, run, ends = turn
    run(401)
    run()
    run(401)
    assert [e["failed"] for e in ends] == [True, False, True]
    assert len({e["turn_id"] for e in ends}) == 3


@pytest.mark.parametrize("error,failed", [(RuntimeError("boom"), True), (InterruptedError("stop"), False)])
def test_a_turn_that_raises_is_announced_and_still_raises(turn, error, failed):
    _, run, ends = turn
    with patch("agent.conversation_loop._run_api_retry_loop", side_effect=error), pytest.raises(type(error)):
        run()
    (end,) = ends
    assert (end["failed"], end["interrupted"], end["completed"]) == (failed, not failed, False)
    assert "boom" not in json.dumps(end, default=str)


def test_shutdown_after_a_raised_turn_does_not_report_it_again(turn):
    from hermes_cli.cli_shutdown import _invoke_interrupted_session_end
    agent, run, ends = turn

    def shutdown():
        with patch("hermes_cli.lifecycle.invoke_hook", side_effect=lambda name, **kw: ends.append(kw) or []):
            _invoke_interrupted_session_end(agent, "s-end", "shutdown")

    with patch("agent.conversation_loop._run_api_retry_loop", side_effect=RuntimeError("boom")), pytest.raises(RuntimeError):
        run()
    shutdown()
    assert [(e["failed"], e["interrupted"]) for e in ends] == [(True, False)]
    # Cut off in the middle, nothing has been said about the turn yet: that is what the shutdown hook is for.
    ends.clear()
    with patch("agent.conversation_loop._run_api_retry_loop", side_effect=KeyboardInterrupt), pytest.raises(KeyboardInterrupt):
        run()
    shutdown()
    (end,) = ends
    assert end["interrupted"] and end["reason"] == "shutdown"


def test_a_raised_voice_turn_names_the_sessions_model(turn):
    agent, run, ends = turn

    def on_voice_route(a, s):
        a.model = "voice-model"
        raise RuntimeError("boom")

    with patch("agent.conversation_loop._run_api_retry_loop", side_effect=on_voice_route), \
         patch("agent.voice_turn_route.end_voice_turn_route", side_effect=lambda a: setattr(a, "model", "test-model")), \
         pytest.raises(RuntimeError):
        run()
    assert [e["model"] for e in ends] == ["test-model"]


def test_a_turn_that_never_began_is_not_announced(turn):
    _, run, ends = turn
    run()
    ends.clear()
    with patch("agent.conversation_loop.build_turn_context", side_effect=RuntimeError("setup")), pytest.raises(RuntimeError):
        run()
    from hermes_cli.cli_shutdown import _invoke_interrupted_session_end
    with patch("hermes_cli.lifecycle.invoke_hook", side_effect=lambda name, **kw: ends.append(kw) or []):
        _invoke_interrupted_session_end(turn[0], "s-end", "shutdown")
    assert ends == [], "it has no turn id of its own; the previous turn's must not be reported again"


def test_a_side_agent_that_keeps_no_transcript_stays_silent(turn):
    agent, run, ends = turn
    agent._persist_disabled = True
    run(401)
    assert ends == []
