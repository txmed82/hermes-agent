"""Live compression config on a session whose context engine is a plugin (hermes-lcm-x's LCMEngine).

The live apply wrote every compressor-only key onto the engine and then called
``cc._coerce_threshold_tokens_cap``, which only the built-in ContextCompressor has, so it raised
``'LCMEngine' object has no attribute '_coerce_threshold_tokens_cap'``: the apply aborted after
clobbering engine-owned state (LCM's ``protect_last_n`` is its fresh-tail count) and a
``model.context_length`` edit never reached the open chat. A plugin engine must get exactly what
agent_init hands it at construction: ``model_thresholds`` plus ``update_model()`` on the window
resolved with the pin.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from agent.context_engine import ContextEngine
from tui_gateway import server
from tui_gateway.session_compression import _apply_live_compression_config


class _PluginEngine(ContextEngine):
    """Minimal plugin engine: no ContextCompressor-only helpers such as _coerce_threshold_tokens_cap."""

    protect_last_n = 24
    threshold_percent = 0.80
    summary_target_ratio = 0.20

    def __init__(self):
        self.update_calls: list[dict] = []

    @property
    def name(self) -> str:
        return "plugin-test"

    def update_from_response(self, usage):
        pass

    def should_compress(self, prompt_tokens=None):
        return False

    def compress(self, messages, current_tokens=None, focus_topic=None, force=False, memory_context=""):
        return messages

    def update_model(self, model, context_length, base_url="", api_key="", provider="", api_mode=""):
        self.update_calls.append({"model": model, "context_length": context_length, "provider": provider})
        self.context_length = context_length
        self.threshold_tokens = int(context_length * self.threshold_percent)


def _engine_session(config_context_length=None):
    engine = _PluginEngine()
    engine.update_model("unset-test-model", 600_000)
    engine.update_calls.clear()
    agent = SimpleNamespace(
        model="unset-test-model", provider="", base_url="", api_key="", api_mode="",
        context_compressor=engine, _config_context_length=config_context_length,
        compression_enabled=True, compression_idle_compact_after_seconds=0,
        codex_responses_native_compaction=False, codex_responses_compact_threshold=200_000,
    )
    return agent, engine


_DEFAULT_PROFILE_COMPRESSION = {
    "enabled": True, "threshold": 0.24, "target_ratio": 0.2, "protect_last_n": 20,
    "proactive_prune_tokens": 48_000, "threshold_tokens": 100_000, "tail_mode": "legacy",
    "idle_compact_after_seconds": 1800,
}


def test_plugin_engine_without_coerce_helper_applies_without_raising():
    agent, engine = _engine_session()
    assert not hasattr(engine, "_coerce_threshold_tokens_cap")

    _apply_live_compression_config(agent, {"compression": dict(_DEFAULT_PROFILE_COMPRESSION)})

    assert agent.compression_idle_compact_after_seconds == 1800


def test_plugin_engine_owned_settings_are_not_clobbered():
    """A fresh build never hands compressor-only keys to a plugin engine; the live apply must not either."""
    agent, engine = _engine_session()

    _apply_live_compression_config(agent, {"compression": dict(_DEFAULT_PROFILE_COMPRESSION)})

    assert engine.protect_last_n == 24
    assert engine.threshold_percent == 0.80
    assert engine.summary_target_ratio == 0.20
    assert engine.threshold_tokens == 480_000
    for attr in ("threshold_tokens_cap", "tail_mode", "proactive_prune_tokens", "_config_threshold_percent"):
        assert attr not in vars(engine), attr
    assert engine.update_calls == []


def test_plugin_engine_context_pin_edit_reaches_the_engine(monkeypatch):
    agent, engine = _engine_session()
    from agent import agent_init

    monkeypatch.setattr(agent_init, "config_context_length_for_runtime", lambda _agent, _cfg=None: 200_000)
    _apply_live_compression_config(agent, {"model": {"context_length": 200_000}, "compression": {}})

    assert agent._config_context_length == 200_000
    assert engine._config_context_length == 200_000
    assert [call["context_length"] for call in engine.update_calls] == [200_000]
    assert engine.threshold_tokens == 160_000

    # Same pin on the next save: no second update_model.
    _apply_live_compression_config(agent, {"model": {"context_length": 200_000}, "compression": {}})
    assert len(engine.update_calls) == 1


def test_plugin_engine_pin_removal_reinfers_the_window(monkeypatch):
    """Removing model.context_length hands the engine the window re-inferred from model metadata."""
    agent, engine = _engine_session(config_context_length=200_000)
    from agent import agent_init, model_metadata

    seen = {}

    def _fake_ctx(model, **kwargs):
        seen.update(kwargs)
        return 512_000

    monkeypatch.setattr(agent_init, "config_context_length_for_runtime", lambda _agent, _cfg=None: None)
    monkeypatch.setattr(model_metadata, "get_model_context_length", _fake_ctx)
    _apply_live_compression_config(agent, {"compression": {}})

    assert seen["config_context_length"] is None
    assert agent._config_context_length is None
    assert [call["context_length"] for call in engine.update_calls] == [512_000]


def test_plugin_engine_failed_update_keeps_pin_and_thresholds(monkeypatch):
    """A failed update_model must not leave the cached pin or thresholds ahead of the engine's window."""
    agent, engine = _engine_session(config_context_length=600_000)
    from agent import agent_init

    def _boom(*_a, **_k):
        raise RuntimeError("engine refused")

    monkeypatch.setattr(agent_init, "config_context_length_for_runtime", lambda _agent, _cfg=None: 200_000)
    monkeypatch.setattr(engine, "update_model", _boom)
    with pytest.raises(RuntimeError, match="engine refused"):
        _apply_live_compression_config(
            agent, {"model": {"context_length": 200_000},
                    "compression": {"model_thresholds": {"unset-test-model": 0.6}}})

    assert agent._config_context_length == 600_000
    assert "model_thresholds" not in vars(engine)
    assert engine.context_length == 600_000


def test_plugin_engine_lmstudio_pin_uses_the_loaded_window(monkeypatch):
    """Construction and the model switch cap the pin by the LM Studio loaded window; so must the live apply."""
    from run_agent import AIAgent
    from agent import agent_init

    agent, engine = _engine_session()
    loads = []
    agent._ensure_lmstudio_runtime_loaded = lambda ctx=None: loads.append(ctx) or 32_768
    agent._effective_lmstudio_context_length = AIAgent._effective_lmstudio_context_length
    monkeypatch.setattr(agent_init, "config_context_length_for_runtime", lambda _agent, _cfg=None: 200_000)

    _apply_live_compression_config(agent, {"model": {"context_length": 200_000}, "compression": {}})

    assert loads == [200_000]
    assert [call["context_length"] for call in engine.update_calls] == [32_768]
    assert agent._config_context_length == 200_000


def test_plugin_engine_custom_provider_window_is_not_a_pin_change(monkeypatch):
    """Construction caches a custom_providers per-model context_length as the pin; an unrelated save
    must not read its absence from model.context_length as a removal."""
    import hermes_cli.config as hermes_config
    from agent import agent_init

    agent, engine = _engine_session(config_context_length=128_000)
    monkeypatch.setattr(agent_init, "config_context_length_for_runtime", lambda _agent, _cfg=None: None)
    monkeypatch.setattr(hermes_config, "get_custom_provider_context_length", lambda **_k: 128_000)

    _apply_live_compression_config(agent, {"compression": {"threshold": 0.3}})

    assert engine.update_calls == []
    assert agent._config_context_length == 128_000


def test_plugin_engine_model_thresholds_edit_re_resolves(monkeypatch):
    agent, engine = _engine_session()

    _apply_live_compression_config(agent, {"compression": {"model_thresholds": {"unset-test-model": 0.6}}})
    assert engine.model_thresholds == {"unset-test-model": 0.6}
    assert len(engine.update_calls) == 1

    _apply_live_compression_config(agent, {"compression": {}})
    assert engine.model_thresholds == {}
    assert len(engine.update_calls) == 2


def test_sync_logs_no_warning_for_plugin_engine(monkeypatch, caplog):
    agent, engine = _engine_session()
    session = {"agent": agent, "session_key": "session-lcm"}
    monkeypatch.setattr(server, "_load_cfg", lambda: {"compression": dict(_DEFAULT_PROFILE_COMPRESSION)})

    with caplog.at_level(logging.INFO, logger="tui_gateway.server"):
        server._sync_agent_compression_with_config("sid-lcm", session)

    assert not [r for r in caplog.records if "Could not apply live compression config" in r.getMessage()]
    assert any("built-in compressor only" in r.getMessage() and "plugin-test" in r.getMessage()
               for r in caplog.records)
    assert agent.compression_idle_compact_after_seconds == 1800
    assert engine.protect_last_n == 24


@pytest.mark.parametrize("raw, expected", [(100_000, 100_000), (None, None), ("bad", None)])
def test_duck_typed_compressor_without_coerce_helper_uses_static_coercion(raw, expected):
    """A non-ContextEngine compressor stand-in keeps the compressor path; the cap coerces through
    ContextCompressor's static helper when the object lacks its own."""
    cc = SimpleNamespace(context_length=600_000, _effective_threshold_percent=lambda _ctx, base: base)
    agent = SimpleNamespace(
        model="unset-test-model", provider="", base_url="", context_compressor=cc,
        compression_enabled=True, compression_idle_compact_after_seconds=0,
        codex_responses_native_compaction=False, codex_responses_compact_threshold=200_000,
    )

    _apply_live_compression_config(agent, {"compression": {"threshold_tokens": raw}})

    assert cc.threshold_tokens_cap == expected
