"""A ``hold_stream`` plugin's session shows the user only the rewritten final, on every chat shape.

Real ``GatewayRunner._run_agent`` + real ``AIAgent`` against a loopback model streaming a reply
that a ``transform_llm_output`` redactor rewrites. The adapters are recording transports (and the
real ``RelayAdapter`` over the stub connector for Slack's stream-is-the-message lane); the base
adapter's own ``_process_message_background`` runs the typing loop and the final send. With
``hold_stream=True`` no draft, edit, native stream frame, split head or commentary bubble ever
carries the raw text, the typing indicator runs while the reply is held, and the final goes out
once, rewritten. The same plugin without the declaration keeps today's stream (control).
"""

import os
from pathlib import Path

import pytest

from gateway.config import Platform, PlatformConfig, StreamingConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionSource
from tests.fakes.fake_llm_provider import FakeLLMServer
from tests.fakes.redactor_plugin import REWRITE, raw_leaks, redactor_home, redactor_turn
from tests.gateway.test_run_progress_topics import _make_runner


class _Chat(BasePlatformAdapter):
    """Recording transport: every send/edit/frame lands in ``log`` as ``(kind, text)``."""

    def __init__(self, *, editable=True, limit=4096):
        super().__init__(PlatformConfig(enabled=True, token="***"), Platform.TELEGRAM)
        self.SUPPORTS_MESSAGE_EDITING, self.MAX_MESSAGE_LENGTH = editable, limit
        self.log, self.typing, self._ids = [], 0, 0

    async def connect(self, *, is_reconnect=False):
        return True

    async def disconnect(self):
        return None

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        for chunk in self.truncate_message(content, self.MAX_MESSAGE_LENGTH):  # what real adapters do
            self._ids += 1
            self.log.append(("send", chunk))
        return SendResult(success=True, message_id=f"m{self._ids}" if self.SUPPORTS_MESSAGE_EDITING else None)

    async def edit_message(self, chat_id, message_id, content, **_):
        if not self.SUPPORTS_MESSAGE_EDITING or len(content) > self.MAX_MESSAGE_LENGTH:
            return SendResult(success=False, error="cannot edit")
        self.log.append(("edit", content))
        return SendResult(success=True, message_id=message_id)

    async def send_typing(self, chat_id, metadata=None):
        self.typing += 1

    async def get_chat_info(self, chat_id):
        return {"id": chat_id}


class _NativeStreamChat(_Chat):
    """WeCom's shape: no edits, a native cumulative stream that opens with an empty seed frame."""

    SUPPORTS_NATIVE_STREAMING = True

    def supports_native_streaming(self, chat_type=None, metadata=None):
        return True

    async def send_stream_frame(self, text, *, finalize=False, chat_id=None, reply_to=None, turn_id=None):
        self.log.append(("frame", text))
        return True


def _relay_slack():
    """Slack fronted by the relay: native ``chat.*Stream`` drafts ARE the message."""
    from gateway.relay.adapter import RelayAdapter
    from tests.gateway.relay.stub_connector import StubConnector
    from tests.gateway.relay.test_relay_slack_dm_streaming import _slack_desc

    desc = _slack_desc(supports_draft_streaming=True)
    adapter = RelayAdapter(PlatformConfig(), desc, transport=StubConnector(desc))
    assert adapter.draft_stream_is_message is True
    return adapter


def _frames(chat):
    if hasattr(chat, "log"):
        return chat.log
    return [(frame["op"], frame.get("content") or frame.get("text") or "") for frame in chat._transport.sent]


CHATS = {
    "edits_in_place": lambda: _Chat(editable=True),
    "cannot_edit": lambda: _Chat(editable=False),
    "splits_long_replies": lambda: _Chat(editable=True, limit=60),
    "native_stream": lambda: _NativeStreamChat(editable=False),
    "relay_stream_is_the_message": _relay_slack,
}


async def _deliver(chat, *, hold, monkeypatch, transform_body=None, expected_final=REWRITE, policy=None):
    import gateway.run as gateway_run
    from hermes_cli import plugins

    home = Path(os.environ["HERMES_HOME"])
    platform = Platform.SLACK if chat.platform == Platform.RELAY else Platform.TELEGRAM
    source = SessionSource(platform=platform, chat_id="c1", chat_type="dm", user_id="u1")
    event = MessageEvent(text="show me the config", source=source, message_type=MessageType.TEXT)
    session_key = f"agent:main:{platform.value}:dm:c1"
    with FakeLLMServer(redactor_turn(delay_per_chunk=0.03)) as srv:
        redactor_home(home, srv.base_url, hold=hold)
        if transform_body is not None:
            plugin = home / "plugins" / "redactor" / "__init__.py"
            registration = "hold_stream=True" if hold else "hold_stream=False"
            plugin.write_text(
                f"def transform(**kwargs):\n    {transform_body}\n\n"
                "def register(ctx):\n"
                f"    ctx.register_hook('transform_llm_output', transform, {registration})\n",
                encoding="utf-8",
            )
        plugins._reset_plugin_managers_for_tests()
        monkeypatch.setattr(gateway_run, "_hermes_home", home)
        monkeypatch.setattr(gateway_run, "_resolve_runtime_agent_kwargs", lambda: {
            "api_key": "sk-fake-e2e", "base_url": srv.base_url, "provider": "custom", "api_mode": "chat_completions"})
        runner = _make_runner(chat)
        runner.adapters[platform] = chat
        runner.config.streaming = StreamingConfig(enabled=True, transport="auto", edit_interval=0.01,
                                                  buffer_threshold=1, cursor="")
        if hasattr(chat, "_capture_scope"):
            chat._capture_scope(event)

        async def handler(event):
            result = await runner._run_agent(message=event.text, context_prompt="", history=[], source=source,
                                             session_id="s1", session_key=session_key)
            if expected_final is not None:
                assert result["final_response"] == expected_final
            return None if result.get("already_sent") else result["final_response"]

        chat.set_message_handler(handler)
        try:
            if policy is None:
                await chat._process_message_background(event, session_key)
            else:
                from agent.governed_turn import governed_turn_scope

                with governed_turn_scope(policy):
                    await chat._process_message_background(event, session_key)
        finally:
            plugins._reset_plugin_managers_for_tests()
    return _frames(chat)


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", CHATS)
async def test_a_held_reply_reaches_the_chat_only_as_the_rewrite(shape, monkeypatch):
    chat = CHATS[shape]()
    frames = await _deliver(chat, hold=True, monkeypatch=monkeypatch)

    assert raw_leaks(text for _, text in frames) == []
    # Only plain sends of the final: nothing streamed, so nothing to edit, seal or close.
    assert {kind for kind, _ in frames} - {"typing"} == {"send"}, frames
    assert " ".join(text for _, text in frames).count("[REDACTED]") == 2
    # The typing indicator is what the user sees while the reply is held.
    assert getattr(chat, "typing", 0) or ("typing", "") in frames


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", ["edits_in_place", "relay_stream_is_the_message"])
async def test_a_transform_that_did_not_ask_keeps_streaming(shape, monkeypatch):
    frames = await _deliver(CHATS[shape](), hold=False, monkeypatch=monkeypatch)

    assert raw_leaks(text for _, text in frames), frames  # the raw reply streamed, as before


@pytest.mark.asyncio
async def test_profile_hold_is_not_strict_validation(monkeypatch):
    # Characterize the legacy contract: an abstention is not an approval, but
    # it still releases the candidate. A governed turn cannot use this contract.
    frames = await _deliver(_Chat(), hold=True, monkeypatch=monkeypatch,
                            transform_body="return None", expected_final=None)
    assert {kind for kind, _ in frames} == {"send"}, frames
    assert raw_leaks(text for _, text in frames), frames


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", CHATS)
async def test_governed_turn_rejects_unapproved_output_without_streaming(shape, monkeypatch):
    from time import monotonic

    from agent.governed_turn import GovernedTurn, WITHHELD_REPLY

    frames = await _deliver(CHATS[shape](), hold=False, monkeypatch=monkeypatch,
                            policy=GovernedTurn(validate=lambda text: False, deadline=monotonic() + 15),
                            expected_final=WITHHELD_REPLY)
    assert not raw_leaks(text for _, text in frames), frames
    import re

    delivery = [(kind, text) for kind, text in frames if kind != "typing"]
    assert delivery and all(kind == "send" for kind, _ in delivery), delivery
    assert " ".join(re.sub(r" \(\d+/\d+\)$", "", text) for _, text in delivery) == WITHHELD_REPLY


@pytest.mark.asyncio
async def test_governed_adapter_checks_expiry_after_releasing_turn_marker(monkeypatch):
    from time import monotonic
    from unittest.mock import AsyncMock

    from agent.governed_turn import GovernedReply, TIMEOUT_REPLY

    chat = _Chat()
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="c1", chat_type="dm", user_id="u1")
    event = MessageEvent(text="request", source=source, message_type=MessageType.TEXT)
    response = GovernedReply("validated synthetic text", monotonic() + 15)

    async def release(_event):
        response.deadline = monotonic() - 1

    monkeypatch.setattr(chat, "_release_turn_marker", release)
    send = AsyncMock(return_value=SendResult(success=True))
    monkeypatch.setattr(chat, "send", send)
    results = []
    await chat._send_governed_reply(event, response, {}, results.append)
    assert send.await_count == 1
    assert send.await_args is not None
    assert send.await_args.kwargs["content"] == TIMEOUT_REPLY
    assert results[0].success


@pytest.mark.asyncio
async def test_governed_adapter_records_cancellation_without_retry(monkeypatch):
    import asyncio
    from time import monotonic
    from unittest.mock import AsyncMock

    from agent.governed_turn import GovernedReply

    chat = _Chat()
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="c1", chat_type="dm", user_id="u1")
    event = MessageEvent(text="request", source=source, message_type=MessageType.TEXT)
    started = asyncio.Event()

    async def send(**_kwargs):
        started.set()
        await asyncio.Future()

    mock = AsyncMock(side_effect=send)
    monkeypatch.setattr(chat, "send", mock)
    monkeypatch.setattr(chat, "_release_turn_marker", AsyncMock())
    results = []
    task = asyncio.create_task(chat._send_governed_reply(
        event, GovernedReply("validated synthetic text", monotonic() + 15), {}, results.append))
    await asyncio.wait_for(started.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert mock.await_count == 1
    assert len(results) == 1 and not results[0].success
