"""Busy=steer preemption: a mid-turn user message interrupts the current step and is answered first.

Colin's rule: a message sent while a turn is running is handled right away as the top priority, not
parked until the next tool-result boundary. Under ``busy=steer`` the in-flight model stream is
aborted through the redirect/stream_interrupt_abort path, a foreground tool wait is released (a
yielding terminal command moves to the background without being killed), and the next model call
carries the work so far plus a short note that the step was cut off so the model answers the new
message first.
"""
from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import run_agent
from agent.prompt_builder import STEER_MARKER_OPEN
from tests.agent.test_run_agent import _mock_response, _mock_tool_call
from tools.registry import registry

# Real terminal tool schema (the test drives the real terminal tool with a long sleep).
import tools.terminal_tool  # registers the terminal tool with the registry

_TERMINAL_FUNCTION = registry.get_entry("terminal").schema
_TERMINAL_SCHEMA = {"type": "function", "function": _TERMINAL_FUNCTION}


def _agent(extra_schemas=()):
    with (
        patch("tools.schemas.get_tool_definitions", return_value=[_TERMINAL_SCHEMA, *extra_schemas]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = run_agent.AIAgent(
            api_key="test-key-1234567890",
            base_url="https://openrouter.ai/api/v1",
            model="test/model",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )
    agent.client = MagicMock()
    agent._cached_system_prompt = "You are helpful."
    agent._use_prompt_caching = False
    agent.tool_delay = 0
    agent.compression_enabled = False
    agent.save_trajectories = False
    return agent


def _wait_until(predicate, timeout: float, what: str) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for {what}")


def _kill_yielded_terminal(messages) -> None:
    """Stop the sleep left running in the background by the yielded terminal call."""
    from terminal_backends.process_registry import process_registry

    for message in list(messages or []):
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or "yielded_to_background" not in content:
            continue
        try:
            payload = json.loads(content)
        except Exception:
            continue
        session_id = payload.get("session_id")
        if session_id:
            try:
                process_registry.kill_process(session_id)
            except Exception:
                pass


def test_steer_during_sleeping_terminal_call_is_answered_first_within_five_seconds(tmp_path):
    agent = _agent()
    agent._disable_streaming = True
    calls = []
    call_lock = threading.Lock()
    steer_text = "URGENT_STEER_ANSWER_THIS_FIRST"
    started_marker = tmp_path / "sleep_started"
    command = f"touch {started_marker} && sleep 120"

    def fake_api(api_kwargs):
        with call_lock:
            calls.append([dict(m) for m in api_kwargs.get("messages", [])])
            index = len(calls)
        if index == 1:
            return _mock_response(
                content=None, finish_reason="tool_calls",
                tool_calls=[_mock_tool_call("terminal", json.dumps({"command": command, "timeout": 120}),
                                            call_id="call_sleep")],
            )
        if index == 2:
            return _mock_response(content="ANSWERED_URGENT_FIRST", finish_reason="stop")
        return _mock_response(content="done", finish_reason="stop")

    agent._interruptible_api_call = fake_api
    result = {}

    def run():
        with (
            patch.object(agent, "_flush_messages_to_session_db", return_value=True),
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result["value"] = agent.run_conversation("start the long command")

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    try:
        _wait_until(lambda: started_marker.exists(), 10, "the sleeping terminal command to start")
        t0 = time.monotonic()
        assert agent.steer(steer_text) is True
        _wait_until(lambda: len(calls) >= 2, 5.0, "the next API call after the steer")
        elapsed = time.monotonic() - t0
        assert elapsed < 5.0, f"next model call took {elapsed:.2f}s after the steer"
        worker.join(timeout=10)
        assert not worker.is_alive(), "turn did not finish after the preempting steer"
    finally:
        if worker.is_alive():
            agent._interrupt_requested = True
            worker.join(timeout=5)
        _kill_yielded_terminal(getattr(agent, "_session_messages", []) or [])

    assert "value" in result, "run_conversation did not return"
    second = calls[1]
    blob = "\n".join(str(m.get("content")) for m in second if isinstance(m, dict))
    assert steer_text in blob and STEER_MARKER_OPEN in blob
    # The interrupted foreground command is noted as cut off/moved to background, with the priority hint.
    assert "Answer the user's new message FIRST" in blob
    tool_then_user = None
    for i, message in enumerate(second):
        if message.get("role") == "assistant" and message.get("tool_calls"):
            ids = [tc.get("id") for tc in message["tool_calls"] if isinstance(tc, dict)]
            following = []
            j = i + 1
            while j < len(second) and second[j].get("role") == "tool":
                following.append(second[j].get("tool_call_id"))
                j += 1
            assert set(ids) <= set(following), "assistant tool_calls without matching tool results"
            if j < len(second):
                tool_then_user = second[j]
            break
    assert tool_then_user is not None and tool_then_user.get("role") == "user"
    assert steer_text in str(tool_then_user.get("content"))
    assert result["value"].get("final_response") == "ANSWERED_URGENT_FIRST"


def _bare_preempt_agent():
    from run_agent import AIAgent

    agent = object.__new__(AIAgent)
    agent._pending_steer = None
    agent._pending_steer_parts = []
    agent._pending_steer_lock = threading.Lock()
    agent._pending_redirect = None
    agent._pending_redirect_lock = threading.Lock()
    agent._pending_redirect_from_steer = False
    agent._model_request_active = threading.Event()
    agent._executing_tools = False
    agent._preempt_requested = False
    agent._execution_thread_id = None
    agent._interrupt_requested = False
    agent._hard_interrupt_requested = threading.Event()
    agent._interrupt_thread_signal_pending = False
    agent._turn_user_intervened = False
    agent._turn_user_steered = False
    agent._tool_worker_threads = None
    agent._tool_worker_threads_lock = threading.Lock()
    agent._active_children = []
    agent._active_children_lock = threading.Lock()
    agent.api_mode = "chat_completions"
    agent.quiet_mode = True
    return agent


def _chunk(text: str | None = None, finish_reason: str | None = None):
    delta = SimpleNamespace(content=text, tool_calls=None, reasoning_content=None, reasoning=None)
    return SimpleNamespace(
        choices=[SimpleNamespace(index=0, delta=delta, finish_reason=finish_reason)],
        model="test/model", usage=None,
    )


class _FakeStream:
    def __init__(self, chunks, wait_event=None, started_event=None):
        self.response = SimpleNamespace(headers={}, status_code=200)
        self._chunks = list(chunks)
        self._wait_event = wait_event
        self._started_event = started_event
        self._index = 0
        self._closed = False

    def __iter__(self):
        return self

    def __next__(self):
        if self._closed:
            raise StopIteration
        if self._started_event is not None:
            self._started_event.set()
        if self._index < len(self._chunks):
            chunk = self._chunks[self._index]
            self._index += 1
            return chunk
        if self._wait_event is not None:
            while not self._wait_event.wait(timeout=0.05):
                pass
        raise StopIteration

    def close(self):
        self._closed = True


class _FakeClient:
    def __init__(self, streams):
        self._streams = list(streams)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if len(self._streams) == 1:
            return self._streams[0]
        return self._streams[min(len(self.calls), len(self._streams)) - 1]


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_steer_during_slow_model_stream_aborts_stream_and_answers_first():
    agent = _agent()
    agent._disable_streaming = False
    abort_event = threading.Event()
    stream_started = threading.Event()
    client_holder = {}

    slow = _FakeStream([_chunk("partial thought")], wait_event=abort_event, started_event=stream_started)
    answer = _FakeStream([_chunk("ANSWERED_URGENT_STREAM"), _chunk(None, "stop")])
    fake_client = _FakeClient([slow, answer])
    client_holder["client"] = fake_client
    calls = []

    agent.client = fake_client
    agent._create_request_openai_client = lambda reason=None, api_kwargs=None: fake_client
    agent._close_request_openai_client = lambda client, reason=None: None
    agent._abort_request_openai_client = lambda client, reason=None: abort_event.set()
    steer_text = "URGENT_STEER_DURING_STREAM"

    def fake_api(api_kwargs):
        # Only used if streaming were disabled; count the call so the assertion names a timeout.
        calls.append([dict(m) for m in api_kwargs.get("messages", [])])
        return _mock_response(content="nonstream", finish_reason="stop")

    agent._interruptible_api_call = fake_api
    result = {}

    def run():
        with (
            patch.object(agent, "_flush_messages_to_session_db", return_value=True),
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result["value"] = agent.run_conversation("think hard about this")

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    try:
        _wait_until(lambda: agent._model_request_active.is_set() and len(fake_client.calls) >= 1, 10,
                    "slow stream request start")
        assert stream_started.wait(timeout=5)
        t0 = time.monotonic()
        assert agent.steer(steer_text) is True
        _wait_until(lambda: len(fake_client.calls) >= 2, 5.0, "the next model request after the steer")
        elapsed = time.monotonic() - t0
        assert elapsed < 5.0, f"next model call took {elapsed:.2f}s after the steer"
        worker.join(timeout=10)
        assert not worker.is_alive(), "turn did not finish after preempting the stream"
    finally:
        if worker.is_alive():
            abort_event.set()
            agent._interrupt_requested = True
            worker.join(timeout=5)

    assert abort_event.is_set(), "the in-flight stream was not aborted through the interrupt/abort path"
    # The second provider request carries the steer text and the priority note, and the turn answers it.
    second = fake_client.calls[1]
    wire = second.get("messages") or []
    serialized = json.dumps(wire, default=str)
    assert steer_text in serialized
    assert "Answer their new message FIRST" in serialized
    assert result["value"].get("final_response") == "ANSWERED_URGENT_STREAM"


def test_a_steer_during_a_non_yielding_tool_is_abandoned_and_answered_first(tmp_path):
    """A foreground tool that ignores yield requests is cut off after the grace window."""
    started = threading.Event()
    release = threading.Event()

    def _sleepy_probe(args, **_kwargs):
        started.set()
        release.wait(8)  # non-cooperative: never yields or checks interrupts
        return "late probe result"

    registry.register(
        name="preempt_probe", toolset="utility",
        schema={"name": "preempt_probe", "description": "sleeps",
                "parameters": {"type": "object", "properties": {}, "required": []}},
        handler=_sleepy_probe, override=True,
    )
    probe_schema = {"type": "function", "function": {
        "name": "preempt_probe", "description": "sleeps",
        "parameters": {"type": "object", "properties": {}, "required": []}}}
    agent = _agent(extra_schemas=[probe_schema])
    agent._disable_streaming = True
    calls = []
    steer_text = "URGENT_DURING_PROBE"

    def fake_api(api_kwargs):
        calls.append([dict(m) for m in api_kwargs.get("messages", [])])
        if len(calls) == 1:
            return _mock_response(content=None, finish_reason="tool_calls",
                                  tool_calls=[_mock_tool_call("preempt_probe", "{}", call_id="call_probe")])
        return _mock_response(content="ANSWERED_PROBE_URGENT", finish_reason="stop")

    agent._interruptible_api_call = fake_api
    result = {}

    def run():
        with (
            patch.object(agent, "_flush_messages_to_session_db", return_value=True),
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result["value"] = agent.run_conversation("run the probe")

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    try:
        _wait_until(started.is_set, 10, "the non-yielding probe tool to start")
        t0 = time.monotonic()
        assert agent.steer(steer_text) is True
        _wait_until(lambda: len(calls) >= 2, 5.0, "the next API call after preempting the probe")
        assert time.monotonic() - t0 < 5.0
        worker.join(timeout=10)
        assert not worker.is_alive()
    finally:
        if worker.is_alive():
            agent._interrupt_requested = True
            worker.join(timeout=5)
        release.set()

    blob = json.dumps(calls[1], default=str)
    assert steer_text in blob
    assert "preempt_probe" in blob and "was cut off because the user sent a new message" in blob
    assert result["value"].get("final_response") == "ANSWERED_PROBE_URGENT"


def test_steer_keeps_current_behavior_while_an_approval_prompt_is_pending():
    """A pending approval prompt is unchanged: the steer buffers instead of preempting the tool wait."""
    from approval.human_wait import human_wait_window

    agent = _bare_preempt_agent()
    agent._executing_tools = True
    agent._execution_thread_id = threading.current_thread().ident
    with human_wait_window("preempt-pending-approval"):
        assert agent.steer("answer the prompt first") is True
        assert agent._pending_steer == "answer the prompt first"
        assert agent._preempt_requested is False
        assert agent._pending_redirect is None
        assert agent._interrupt_requested is False
    # Once the prompt is answered, a new steer preempts the foreground wait again.
    assert agent.steer("now interrupt") is True
    assert agent._preempt_requested is True


def test_preempting_model_request_settles_the_transferred_steer_ticket():
    from agent.interrupt_control import reconcile_steer_tickets
    from agent.turn_iteration_prep import _apply_active_turn_redirect

    agent = _bare_preempt_agent()
    agent._model_request_active.set()
    assert agent.steer("change of plan", ticket="adm-1", voice="push_to_talk", submission="sub-1") is True
    assert agent._pending_steer is None
    # The steer is transferred to the redirect queue as a real SteerPart, keeping its surface metadata.
    assert agent._pending_redirect == "change of plan"
    assert agent._interrupt_requested is True
    assert agent._pending_redirect_from_steer is True
    assert agent._pending_redirect_parts[0].ticket == "adm-1"
    assert agent._pending_redirect_parts[0].voice == "push_to_talk"
    assert agent._pending_redirect_parts[0].submission == "sub-1"
    text, priority, tickets = agent._drain_pending_redirect_bundle()
    assert (text, priority, tickets) == ("change of plan", True, ["adm-1"])
    # Drained but not appended yet: the ticket still reads pending, so a Stop/failure before the
    # actual append leaves it reclaimable.
    assert agent.steer_evidence("adm-1") is None
    assert reconcile_steer_tickets(agent) == {"adm-1": "pending"}
    # In flight between drain and append: already in the turn text, so not withdrawable.
    assert agent.withdraw_steer("adm-1") is False
    messages = [{"role": "user", "content": "original"}]
    _apply_active_turn_redirect(agent, messages, text, priority=priority)
    agent._settle_transferred_steer_tickets(tickets, True)
    assert agent.steer_evidence("adm-1") == "needs_confirmation"
    assert agent.withdraw_steer("adm-1") is False

    # Dropped by a Stop before drain, or drained and never appended, the ticket reads undelivered.
    agent2 = _bare_preempt_agent()
    agent2._model_request_active.set()
    agent2.steer("dropped before append", ticket="adm-2")
    agent2.clear_interrupt()
    assert agent2.withdraw_steer("adm-2") is True

    agent3 = _bare_preempt_agent()
    agent3._model_request_active.set()
    agent3.steer("drained then aborted", ticket="adm-3")
    agent3._drain_pending_redirect_bundle()
    assert agent3.withdraw_steer("adm-3") is False, "in flight to append: not yet reclaimable"
    agent3.clear_interrupt()  # abort before append releases the in-flight marker
    assert agent3.withdraw_steer("adm-3") is True

    # An append failure releases the in-flight marker through the unconsumed settlement path.
    agent4 = _bare_preempt_agent()
    agent4._model_request_active.set()
    agent4.steer("append raised", ticket="adm-4")
    _text, _priority, tickets4 = agent4._drain_pending_redirect_bundle()
    assert agent4.withdraw_steer("adm-4") is False
    agent4._settle_transferred_steer_tickets(tickets4, False)
    assert agent4.withdraw_steer("adm-4") is True


def test_hard_stop_drops_a_pending_preempt_correction_without_rebuffering():
    agent = _bare_preempt_agent()
    agent._model_request_active.set()
    assert agent.steer("stop means drop this", ticket="adm-stop") is True
    assert agent._pending_redirect == "stop means drop this"
    agent.hard_interrupt()
    assert agent._pending_redirect is None
    assert agent._pending_steer is None, "a hard user Stop must not hand the dropped steer back"
    assert agent.withdraw_steer("adm-stop") is True


def test_unfinished_preempt_result_distinguishes_never_started_from_in_flight():
    from agent.tool_executor import _unfinished_tool_result

    agent = _bare_preempt_agent()
    emitted = []
    ref = SimpleNamespace(name="probe", args={"x": 1}, emit_post=lambda *a, **kw: emitted.append((a[1], kw)))
    text, _duration, disposition = _unfinished_tool_result(
        agent, ref, timed_out=False, timeout_s=None, started=False, preempted=True)
    assert "was not started" in text and disposition == "none"
    assert emitted[-1][1]["error_type"] == "tool_preempted"
    text, _duration, disposition = _unfinished_tool_result(
        agent, ref, timed_out=False, timeout_s=None, started=True, preempted=True)
    assert "was cut off because the user sent a new message" in text and disposition == "unknown"


def test_steer_preemption_after_an_existing_redirect_keeps_the_priority_note():
    from agent.turn_iteration_prep import _apply_active_turn_redirect

    agent = _bare_preempt_agent()
    agent._model_request_active.set()
    assert agent.redirect("first correction") is True
    assert agent._pending_redirect_from_steer is False
    assert agent.steer("urgent new message") is True
    assert agent._pending_redirect_from_steer is True
    text, priority, tickets = agent._drain_pending_redirect_bundle()
    assert priority is True and tickets == []
    assert "first correction" in text and "urgent new message" in text
    messages = [{"role": "user", "content": "original"}]
    _apply_active_turn_redirect(agent, messages, text, priority=priority)
    assert "Answer their new message FIRST" in messages[-1]["api_content"]


def test_unapplied_preempt_redirect_leaves_ticket_withdrawable():
    agent = _bare_preempt_agent()
    agent._model_request_active.set()
    agent.steer("never applied", ticket="adm-unapplied")
    text, _priority, tickets = agent._drain_pending_redirect_bundle(unapplied=True)
    assert text is None and tickets == []
    assert "_preempt_redirect_tickets" not in vars(agent)
    assert agent.withdraw_steer("adm-unapplied") is True


def test_preempt_deferral_consumes_yields_only_for_prompt_waiting_worker():
    from agent.tool_executor_deadline import _preempt_deferred_for_human_prompt
    from approval.human_wait import human_wait_window
    from tools.context import consume_yield, request_yield

    agent = _bare_preempt_agent()
    agent._preempt_requested = True
    entered, release = threading.Event(), threading.Event()
    parked = []

    def park():
        parked.append(threading.current_thread().ident)
        with human_wait_window("preempt-defer-yield-test"):
            entered.set()
            release.wait(5)

    thread = threading.Thread(target=park, daemon=True)
    thread.start()
    assert entered.wait(5)
    other_tid = threading.current_thread().ident
    agent._tool_worker_threads = {parked[0], other_tid}
    request_yield(parked[0])
    request_yield(other_tid)
    try:
        assert _preempt_deferred_for_human_prompt(agent) is True
        assert agent._preempt_requested is False
        assert consume_yield(parked[0]) is False, "the parked worker's yield is consumed"
        assert consume_yield(other_tid) is True, "an unrelated worker keeps its yield handoff"
    finally:
        release.set()
        thread.join(5)
        consume_yield(parked[0])
        consume_yield(other_tid)


def test_steer_preemption_does_not_interrupt_running_children():
    agent = _bare_preempt_agent()
    child_interrupted = []

    class _Child:
        def interrupt(self, *args, **kwargs):
            child_interrupted.append(args)

        def hard_interrupt(self, *args, **kwargs):
            child_interrupted.append(("hard", args))

    agent._executing_tools = True
    agent._active_children.append(_Child())
    assert agent.steer("answer me now") is True
    assert agent._preempt_requested is True
    assert agent._interrupt_requested is False
    assert child_interrupted == []
    assert agent._pending_steer == "answer me now"


def test_concurrent_batch_preemption_abandons_non_yielding_calls():
    """A concurrent batch abandons non-yielding calls after the bounded grace with cancelled results."""
    from agent.tool_executor import execute_tool_calls_concurrent

    started, release, calls = threading.Event(), threading.Event(), []
    lock = threading.Lock()

    def _probe(args, **_kwargs):
        with lock:
            calls.append(args.get("n"))
            if len(calls) == 2:
                started.set()
        release.wait(8)
        return "late concurrent result"

    registry.register(
        name="preempt_pair_probe", toolset="utility",
        schema={"name": "preempt_pair_probe", "description": "sleeps",
                "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}, "required": []}},
        handler=_probe, override=True,
    )
    schema = {"type": "function", "function": {
        "name": "preempt_pair_probe", "description": "sleeps",
        "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}, "required": []}}}
    agent = _agent(extra_schemas=[schema])
    agent._disable_streaming = True
    messages = [{"role": "user", "content": "run both probes"}]
    tool_calls = [
        _mock_tool_call("preempt_pair_probe", json.dumps({"n": 1}), call_id="call_probe_1"),
        _mock_tool_call("preempt_pair_probe", json.dumps({"n": 2}), call_id="call_probe_2"),
    ]
    errors = []

    def run():
        agent._executing_tools = True
        try:
            with (
                patch.object(agent, "_flush_messages_to_session_db", return_value=True),
                patch.object(agent, "_persist_session"),
            ):
                execute_tool_calls_concurrent(agent, SimpleNamespace(tool_calls=tool_calls), messages, "task")
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)
        finally:
            agent._executing_tools = False

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    try:
        _wait_until(started.is_set, 10, "both concurrent probes to start")
        t0 = time.monotonic()
        assert agent.steer("SWITCH_TO_THIS_FIRST") is True
        worker.join(timeout=10)
        assert not worker.is_alive(), "concurrent batch did not abandon after the preempting steer"
        assert time.monotonic() - t0 < 8.0
    finally:
        release.set()
        if worker.is_alive():
            worker.join(timeout=5)

    assert errors == []
    tool_rows = [m for m in messages if m.get("role") == "tool"]
    assert [m.get("tool_call_id") for m in tool_rows] == ["call_probe_1", "call_probe_2"]
    for row in tool_rows:
        assert "was cut off because the user sent a new message" in row.get("content", "")
    assert any(m.get("role") == "user" and "SWITCH_TO_THIS_FIRST" in str(m.get("content")) for m in messages)
