"""#99859 (R2): the TUI gateway's model-serving JSON-RPCs on code skew.

The Desktop's Models page reaches the same inventory through ``model.options`` /
``model.save_key`` that the browser dashboard reaches through the guarded
``/api/model/options``; a backend kept alive across ``hermes update`` serves stale
``sys.modules`` and would resolve a post-update model string against them (the
reporter's ``agent_init_failed``). ``model.options`` answers the list this process built
before the update; with none, and always for ``model.save_key``, the RPC answers the same
"restart" error the gateway's ``/model`` switch returns and never reaches the payload build.
"""

from __future__ import annotations

from unittest.mock import Mock

import pytest

from hermes_cli import model_skew
from tui_gateway import server


def _call(method: str, params: dict | None = None) -> dict:
    return server._methods[method]("rid", params or {})


def test_stale_model_options_refuses_instead_of_building(tmp_path, monkeypatch):
    from gateway import code_skew

    monkeypatch.setattr(code_skew, "detect_code_skew", lambda: ("abc1234567", "def4567890"))
    builds = []
    monkeypatch.setattr("hermes_cli.inventory.build_model_options_payload",
                        Mock(side_effect=lambda *a, **k: builds.append(1)))

    resp = _call("model.options")
    assert resp.get("error") is not None, resp
    assert resp["error"]["code"] == 5098
    assert "abc1234567" in resp["error"]["message"]
    assert "def4567890" in resp["error"]["message"]
    assert "restart" in resp["error"]["message"].lower()
    assert builds == []


def test_stale_model_save_key_refuses_instead_of_writing(tmp_path, monkeypatch):
    from gateway import code_skew

    monkeypatch.setattr(code_skew, "detect_code_skew", lambda: ("abc1234567", "def4567890"))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    resp = _call("model.save_key", {"slug": "zai", "api_key": "sk-canary"})
    assert resp.get("error") is not None, resp
    assert resp["error"]["code"] == 5098
    # The stale process never touches the key store.
    assert "sk-canary" not in (tmp_path / ".env").read_text(encoding="utf-8") if (tmp_path / ".env").exists() else True


def test_fresh_model_options_builds_payload_unchanged(tmp_path, monkeypatch):
    from gateway import code_skew

    monkeypatch.setattr(code_skew, "detect_code_skew", lambda: None)
    monkeypatch.setattr(server, "_hermes_home", tmp_path)
    monkeypatch.setattr(server, "_cfg_cache", None)
    monkeypatch.setattr(server, "_cfg_sig", None)
    monkeypatch.setattr(server, "_cfg_path", None)
    expected = {"providers": []}
    monkeypatch.setattr("hermes_cli.inventory.build_model_options_payload",
                        Mock(return_value=expected))

    resp = _call("model.options")
    assert "result" in resp, resp
    assert resp["result"] == expected


@pytest.fixture
def listed(monkeypatch):
    """This process listed anthropic/claude-b, then the checkout moved."""
    from gateway import code_skew

    monkeypatch.setattr(model_skew, "_payloads", {})
    model_skew.load_switch_modules()
    model_skew._remember((False, False), {
        "providers": [{"slug": "anthropic", "name": "Anthropic", "models": ["claude-a", "claude-b"]}],
        "model": "claude-a", "provider": "anthropic"})
    monkeypatch.setattr(code_skew, "detect_code_skew", lambda: ("abc1234567", "def4567890"))


def test_stale_model_options_serves_the_list_built_before_the_update(listed, monkeypatch):
    monkeypatch.setattr("hermes_cli.inventory.build_model_options_payload",
                        Mock(side_effect=AssertionError("built on stale code")))
    result = _call("model.options", {"explicit_only": True})["result"]
    assert result["restart_pending"] is True
    assert result["providers"][0]["models"] == ["claude-a", "claude-b"]
    from tui_gateway.contracts.config_free_tier_control import ModelOptionsResult
    ModelOptionsResult.model_validate(result)  # the flag is part of the wire contract


@pytest.mark.parametrize(("model", "own_swap", "switched"), [
    ("claude-b", False, True), ("claude-next", False, False),
    ("claude-next", True, True)])  # config adoption / MoA restore: not a pick from the list
def test_stale_session_switches_only_to_a_listed_model(listed, monkeypatch, model, own_swap, switched):
    from hermes_cli.model_switch import ModelSwitchResult

    agent = Mock(provider="anthropic", model="claude-a", base_url="", api_key="k", session_id="s")
    session = {"agent": agent, "session_key": "k", "history": []}
    monkeypatch.setattr("hermes_cli.model_switch.switch_model", lambda **k: ModelSwitchResult(
        success=True, target_provider="anthropic", new_model=k["raw_input"]))
    for name in ("_restart_slash_worker", "_persist_live_session_runtime", "_persist_live_session_system_prompt",
                 "_append_model_switch_marker", "_emit_session_info", "_merge_preflight_warning"):
        monkeypatch.setattr(server, name, Mock())

    def switch():
        return server._apply_model_switch(
            "sid", session, f"{model} --provider anthropic", confirm_expensive_model=True, persist_override=False,
            count_switch=not own_swap)
    if switched:
        assert switch()["value"] == model
        assert agent.switch_model.call_args.kwargs["new_model"] == model
    else:
        with pytest.raises(ValueError, match="def4567890"):
            switch()
        agent.switch_model.assert_not_called()
        assert "model_override" not in session
