"""Capability rules go by family and version, so a new release inherits them."""

import pytest

from agent import models_dev
from agent.anthropic_adapter import _get_anthropic_max_output, build_anthropic_kwargs
from agent.anthropic_thinking_policy import claude_family_version, thinking_is_mandatory
from agent.gemini_model_family import gemini_requires_tool_call_ids, gemini_uses_thinking_level, gemini_version
from agent.model_metadata import (
    _resolve_codex_oauth_context_length_with_source, get_model_context_length, is_anthropic_fast_mode_model)
from agent.reasoning_effort import CODEX_ASTRA_EFFORTS, codex_supported_efforts, gemini_thinking_config


@pytest.fixture
def registry(monkeypatch):
    def install(models):
        monkeypatch.setattr(models_dev, "fetch_models_dev", lambda *_a, **_kw: {"anthropic": {"models": models}})
    install({})
    return install


@pytest.mark.parametrize("model", [
    "claude-opus-5-6", "anthropic/claude-opus-5.6", "claude-opus-5-6-20261221", "claude-opus-5-6:fast",
    "us.anthropic.claude-opus-5-6-v1:0", "claude-sonnet-5-6", "claude-opus-5-7", "claude-opus-6", "claude-mythos-preview"])
def test_thinking_off_is_never_sent_where_it_answers_400(model):
    assert thinking_is_mandatory(model)
    kwargs = build_anthropic_kwargs(model, [{"role": "user", "content": "hi"}], None, 4096, {"enabled": False})
    assert "thinking" not in kwargs


@pytest.mark.parametrize("model", ["claude-opus-5", "claude-opus-5-20260724", "claude-opus-4-8", "claude-sonnet-5",
                                   "claude-haiku-5-5", "claude-sonnet-5-5", "gpt-6-sol", "", None])
def test_models_with_an_off_switch_are_not_mandatory(model):
    assert not thinking_is_mandatory(model)


def test_version_parsing_keeps_dates_out_and_accepts_suffixes():
    assert claude_family_version("claude-opus-4-20250514") == ("opus", (4, 0))
    assert claude_family_version("claude-opus-5-6[1m]") == ("opus", (5, 6))


def test_fast_mode_follows_the_registry_for_models_the_code_does_not_know(registry):
    """Opus 5.6 launched without fast mode on the Claude API; it turns on when the registry lists it."""
    assert is_anthropic_fast_mode_model("claude-opus-5-5")
    assert not is_anthropic_fast_mode_model("claude-opus-5-6")
    fast = {"experimental": {"modes": {"fast": {"provider": {"body": {"speed": "fast"}}}}}}
    registry({"claude-opus-5-6": fast, "claude-opus-5-7": {"experimental": {"modes": {"fast": {}}}}})
    assert is_anthropic_fast_mode_model("anthropic/claude-opus-5.6")
    assert not is_anthropic_fast_mode_model("claude-opus-5-7")


def test_max_output_uses_the_registry_only_where_the_table_has_no_entry(registry):
    assert _get_anthropic_max_output("claude-opus-5-7") == 128_000
    registry({"claude-opus-5-7": {"limit": {"output": 256_000}}, "claude-opus-4-8": {"limit": {"output": 1}}})
    assert _get_anthropic_max_output("anthropic/claude-opus-5.7") == 256_000
    assert _get_anthropic_max_output("claude-opus-4-8") == 128_000


def test_context_window_of_a_new_claude(registry):
    assert get_model_context_length("claude-opus-5-7", provider="anthropic") == 1_000_000


@pytest.mark.parametrize("model", ["gpt-6.3-astra", "openai/gpt-6.4-sol", "gpt-7-sol", "gpt-6.3-astra-2026-12-11"])
def test_new_gpt_releases_take_max_and_never_none(model):
    assert codex_supported_efforts(model) == CODEX_ASTRA_EFFORTS


def test_gpt61_terra_keeps_its_off_switch_and_reaches_max():
    assert {"none", "max"} <= set(codex_supported_efforts("gpt-6.1-terra"))


def test_unknown_gpt6_on_codex_never_assumes_the_direct_api_window(registry):
    assert _resolve_codex_oauth_context_length_with_source("gpt-6.4-sol") == (272_000, "fallback")


@pytest.fixture
def google_registry(monkeypatch):
    effort = {"reasoning_options": [{"type": "effort", "values": ["minimal", "low", "medium", "high", "xhigh"]}]}
    monkeypatch.setattr(models_dev, "fetch_models_dev", lambda *_a, **_kw: {"google": {"models": {
        "gemini-helium": effort, "gemini-flash-latest": effort, "gemini-computer-use": {"tool_call": True}}}})


@pytest.mark.parametrize("model,codename", [
    ("gemini-helium", True), ("google/gemini-helium", True), ("gemini-flash-latest", False),
    ("gemini-computer-use", False), ("gemini-pro", False), ("gemini-exp-1206", False), ("gemini-2.5-flash", False)])
def test_codenamed_gemini_counts_as_the_newest_generation(google_registry, model, codename):
    """Only an id the registry lists with effort levels; the shape of the name is not enough."""
    assert (gemini_version(model) >= (4, 0)) is codename
    assert gemini_requires_tool_call_ids(model) is codename


def test_unnumbered_gemini_stays_unversioned_without_a_registry(registry):
    assert gemini_version("gemini-helium") == (4, 0)  # released, so known without the registry
    assert gemini_version("gemini-unobtainium") == (0, 0)  # a codename only the registry can confirm


def test_effort_reaches_new_gemini_models(google_registry):
    for model in ("gemini-helium", "gemini-4-xenon"):
        assert gemini_uses_thinking_level(model)
        assert gemini_thinking_config(model, {"enabled": True, "effort": "high"}) == {
            "includeThoughts": True, "thinkingLevel": "high"}
