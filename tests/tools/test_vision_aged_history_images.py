"""Earlier turns' tool screenshots past ``vision.replay_recent_images`` become text stubs (Bot Chat,
2026-12-17): 62 inline ``computer_use`` / ``vision_analyze`` images (~20 MB of base64) rode a long-lived
chat, every compaction re-persisted them from the live list and LCM's ingest could no longer finish.
"""
from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

from agent.model_metadata import estimate_messages_tokens_rough
from tests.agent.test_run_agent import _mock_response
from tools import vision_tools_history_budget as budget

_B64 = "data:image/png;base64," + "iVBORw0KGgo" * 30_000  # ~330 KB, a real capture's size


def _capture(n: int) -> list[dict]:
    """One computer_use capture exchange as the live loop leaves it (text names the saved file)."""
    path = f"/Users/me/.hermes/cache/images/computer_use_{n:02d}.png"
    return [
        {"role": "user", "content": f"look {n}"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": f"cu{n}", "type": "function", "function": {"name": "computer_use", "arguments": '{"action": "capture"}'}}]},
        {"role": "tool", "tool_call_id": f"cu{n}", "name": "computer_use", "content": [
            {"type": "text", "text": f"capture mode=vision 1280x900\n  (shareable screenshot saved to {path})"},
            {"type": "image_url", "image_url": {"url": _B64}}]},
        {"role": "assistant", "content": f"saw {n}"},
    ]


def _vision_load(n: int, source: str) -> list[dict]:
    """A native vision_analyze load: the result text does not name the file, the call arguments do."""
    return [
        {"role": "user", "content": f"what is in {n}"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": f"va{n}", "type": "function", "function": {
                "name": "vision_analyze", "arguments": json.dumps({"image_url": source, "question": "what?"})}}]},
        {"role": "tool", "tool_call_id": f"va{n}", "name": "vision_analyze", "content": [
            {"type": "text", "text": "Image loaded into your context — you can see it natively now."},
            {"type": "image_url", "image_url": {"url": _B64}}]},
        {"role": "assistant", "content": f"it shows {n}"},
    ]


def _history(captures: int) -> list[dict]:
    return [m for n in range(captures) for m in _capture(n)]


def _inline(messages) -> list[str]:
    """tool_call_ids whose result still carries an image part."""
    return [m["tool_call_id"] for m in messages if m.get("role") == "tool" and isinstance(m.get("content"), list)
            and any(p.get("type") == "image_url" for p in m["content"])]


def test_only_the_newest_window_stays_inline_and_older_ones_name_their_file():
    history = _history(9)
    ids = [id(m) for m in history]

    assert budget.stub_aged_history_images(history, keep=3) == 6

    assert _inline(history) == ["cu6", "cu7", "cu8"]
    assert [id(m) for m in history] == ids  # edited in place: identity carries the persistence markers
    old = next(m for m in history if m.get("tool_call_id") == "cu0")
    assert isinstance(old["content"], str) and "data:image" not in old["content"]
    assert old["content"].startswith("capture mode=vision 1280x900")
    assert "saved at /Users/me/.hermes/cache/images/computer_use_00.png" in old["content"]


def test_window_is_strict_when_one_image_ages_out():
    history = _history(4)
    assert budget.stub_aged_history_images(history, keep=3) == 1
    assert _inline(history) == ["cu1", "cu2", "cu3"]
    assert budget.stub_aged_history_images(history, keep=3) == 0


def test_zero_window_stubs_every_earlier_image():
    history = _history(2)
    assert budget.stub_aged_history_images(history, keep=0) == 2
    assert _inline(history) == []


def test_vision_analyze_stub_names_the_source_from_the_call_arguments():
    history = _vision_load(0, "/Users/me/Downloads/receipt.jpg") + _vision_load(1, "data:image/png;base64,AAAA") + _history(3)
    budget.stub_aged_history_images(history, keep=1)
    by_id = {m.get("tool_call_id"): m["content"] for m in history if m.get("role") == "tool"}
    assert "saved at /Users/me/Downloads/receipt.jpg" in by_id["va0"]
    # A data URL is no source anyone can reopen; the stub says the image was removed and nothing more.
    assert by_id["va1"].endswith("[image removed from chat history to keep context small]")


def test_multimodal_envelope_and_user_images_are_handled():
    envelope = {"_multimodal": True, "content": [{"type": "text", "text": "shot"},
                                                 {"type": "image_url", "image_url": {"url": _B64}}]}
    user_photo = {"role": "user", "content": [{"type": "text", "text": "this"},
                                              {"type": "image_url", "image_url": {"url": _B64}}]}
    history = [user_photo, {"role": "tool", "tool_call_id": "x", "content": envelope}, *_history(1)]
    budget.stub_aged_history_images(history, keep=1)
    assert history[1]["content"].startswith("shot\n[image removed")
    assert history[0] is user_photo and user_photo["content"][1]["type"] == "image_url"  # agent.image_replay owns these


def test_url_paths_are_not_mistaken_for_saved_files():
    history = [{"role": "tool", "tool_call_id": "b0", "content": [
        {"type": "text", "text": "fetched https://example.com/logo.png ok"},
        {"type": "image_url", "image_url": {"url": _B64}}]}, *_history(1)]
    budget.stub_aged_history_images(history, keep=1)
    assert "saved at" not in history[0]["content"]


def _one_result(content, **extra) -> list[dict]:
    return [{"role": "tool", "tool_call_id": "r0", "content": content, **extra}, *_history(1)]


def test_saved_path_sources_in_priority_order():
    image = {"type": "image_url", "image_url": {"url": _B64}}
    envelope = {"_multimodal": True, "meta": {"screenshot_path": "/tmp/shots/meta.png"},
                "content": [{"type": "text", "text": "see /tmp/other.png"}, image]}
    cases = [
        (envelope, "saved at /tmp/shots/meta.png"),
        ([{"type": "text", "text": "MEDIA:/tmp/mcp/frame.jpg"}, image], "saved at /tmp/mcp/frame.jpg"),
        ([{"type": "text", "text": "old /tmp/a.png then new /tmp/b.png"}, image], "saved at /tmp/b.png"),
        ([{"type": "input_text", "text": "screenshot saved to ~/cache/c.webp, done"}, image], "saved at ~/cache/c.webp"),
    ]
    for content, expected in cases:
        history = _one_result(content)
        budget.stub_aged_history_images(history, keep=1)
        assert expected in history[0]["content"], history[0]["content"]


def test_a_non_image_path_argument_is_not_named_as_the_saved_image():
    history = [{"role": "assistant", "content": "", "tool_calls": [{"id": "r0", "type": "function", "function": {
        "name": "mcp_capture", "arguments": json.dumps({"path": "/Users/me/project", "screenshot_path": "/tmp/x.png"})}}]},
        *_one_result([{"type": "text", "text": "captured"}, {"type": "image_url", "image_url": {"url": _B64}}])]
    budget.stub_aged_history_images(history, keep=1)
    assert "saved at /tmp/x.png" in history[1]["content"]


def test_durable_rows_compared_by_content_are_left_alone():
    """A durable dict without a CAS digest is matched to its stored row by content (the store's
    held-history and prune checks); rewriting it would fence the next compaction as a foreign edit."""
    shot = [{"type": "text", "text": "saved to /tmp/s.png"}, {"type": "image_url", "image_url": {"url": _B64}}]
    by_content = {"role": "tool", "tool_call_id": "d0", "content": list(shot), "_db_persisted": True, "_row_id": 7}
    by_digest = {"role": "tool", "tool_call_id": "d1", "content": list(shot), "_db_persisted": True,
                 "_row_id": 8, "_db_row_snapshot": "abc123"}
    history = [by_content, by_digest, *_history(1)]
    assert budget.stub_aged_history_images(history, keep=1) == 2
    assert isinstance(by_content["content"], list)
    assert by_digest["content"].startswith("saved to /tmp/s.png\n[image removed")
    assert by_digest["_db_persisted"] is True and by_digest["_row_id"] == 8


def test_window_follows_config(monkeypatch):
    monkeypatch.setattr(budget, "_cfg_vision", lambda key, default=None: 1 if key == "replay_recent_images" else default)
    history = _history(4)
    budget.stub_aged_history_images(history)
    assert _inline(history) == ["cu3"]
    monkeypatch.setattr(budget, "_cfg_vision", lambda key, default=None: "lots" if key == "replay_recent_images" else default)
    assert budget.resolve_history_inline_images() == 0  # unusable value disables, as agent.image_replay does


def test_token_estimate_of_stubbed_history_drops_the_images():
    history = _history(12)
    before = estimate_messages_tokens_rough(history)
    budget.stub_aged_history_images(history, keep=3)
    after = estimate_messages_tokens_rough(history)
    assert len(_inline(history)) == 3
    # Nine flat-priced images gone; the stub text costs a few dozen tokens each, never the base64.
    assert after < before
    assert after < estimate_messages_tokens_rough([m for m in history if m.get("role") != "tool"]) + 3 * 5_000


def _loop_agent():
    from run_agent import AIAgent
    with (patch("tools.schemas.get_tool_definitions", return_value=[]),
          patch("tools.schemas.check_toolset_requirements", return_value={}),
          patch("agent.process_bootstrap.OpenAI")):
        agent = AIAgent(api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1",
                        quiet_mode=True, skip_context_files=True, skip_memory=True)
    agent.client = MagicMock()
    agent._disable_streaming = True
    agent._cached_system_prompt = "You are helpful."
    agent._use_prompt_caching = False
    agent.compression_enabled = False
    agent.save_trajectories = False
    return agent


def test_resumed_turn_sends_and_keeps_only_the_window(monkeypatch):
    """Through ``run_conversation``: a resumed history of 9 captures reaches the provider (and the turn's
    message list, which compaction and LCM read) with only the newest window inline, stubs naming files."""
    monkeypatch.setattr(budget, "_cfg_vision", lambda key, default=None: 3 if key == "replay_recent_images" else default)
    agent = _loop_agent()
    sent = []

    def model_call(api_kwargs):
        sent.append(api_kwargs)
        return _mock_response(content="ok", finish_reason="stop")

    agent._interruptible_api_call = model_call
    agent._model_supports_vision = lambda: True  # a vision model: the wire keeps image parts as they are
    history = _history(9)
    with (patch.object(agent, "_flush_messages_to_session_db"), patch.object(agent, "_persist_session"),
          patch.object(agent, "_save_trajectory"), patch.object(agent, "_cleanup_task_resources")):
        result = agent.run_conversation("and now?", conversation_history=history)

    wire = json.dumps(sent[0]["messages"])
    assert wire.count("data:image/png;base64,") == 3
    assert wire.count("[image removed from chat history") == 6
    assert "computer_use_00.png (open it again" in wire
    assert _inline(result["messages"]) == ["cu6", "cu7", "cu8"]


def test_sqlite_compaction_and_reload_keep_only_newest_tool_images(tmp_path, monkeypatch):
    from agent.compaction.conversation_compression_archive import commit_compaction
    from persistence.conversation.messages import ConversationRequest, NewMessage
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_read import conversation
    from tests.fixtures.storage_seed import seed_session

    monkeypatch.setattr(budget, "resolve_history_inline_images", lambda: 3)
    with open_persistence(profile_scope(home=tmp_path)) as db:
        seed_session(db, "images", "desktop")
        # Reproduce the legacy generation written from the live tool-result list.
        history = _history(7)
        history[2]["content"] = {"_multimodal": True, "content": history[2]["content"]}
        db.messages.append_batch("images", [NewMessage.from_live(m) for m in history])
        request = ConversationRequest(repair_alternation=True, include_row_ids=True)
        legacy = conversation(db, "images", request)
        assert _inline(legacy) == [f"cu{n}" for n in range(1, 7)]
        assert legacy[2]["content"]["_multimodal"] is True
        assert legacy[2]["_db_row_snapshot"]
        before = estimate_messages_tokens_rough(legacy)

        commit_compaction(None, db, "images", legacy)
        loaded = conversation(db, "images", request)

        assert _inline(loaded) == ["cu4", "cu5", "cu6"]
        oldest = next(m["content"] for m in loaded if m.get("tool_call_id") == "cu0")
        assert "saved at /Users/me/.hermes/cache/images/computer_use_00.png" in oldest
        assert "data:image" not in oldest
        assert estimate_messages_tokens_rough(loaded) < before


def test_window_counts_images_not_tool_results():
    image = {"type": "image_url", "image_url": {"url": _B64}}
    history = _one_result([{"type": "text", "text": "two snapshots"}, image, image])
    assert budget.stub_aged_history_images(history, keep=2) == 1
    assert history[0]["content"][1]["type"] == "text"
    assert history[0]["content"][2] == image
    assert json.dumps(history).count("data:image/png;base64,") == 2
