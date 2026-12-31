"""Regression tests for xAI curated + models.dev picker-time merge."""

from unittest.mock import patch

from hermes_cli.models import (
    _PROVIDER_MODELS,
    detect_provider_for_model,
    model_supports_fast_mode,
    provider_model_ids,
    resolve_fast_mode_overrides,
)
from hermes_cli.models_validate import validate_requested_model


def test_xai_oauth_picker_merges_models_dev_at_call_time():
    """xai-oauth must not return the import-frozen list; merge at picker time."""
    top = _PROVIDER_MODELS["xai-oauth"][0]
    mdev = ["grok-build-0.1", "grok-new-from-models-dev", top]
    with patch("agent.models_dev.list_agentic_models", return_value=mdev) as mocked:
        models = provider_model_ids("xai-oauth")

    mocked.assert_called()
    assert models[0] == top
    assert "grok-new-from-models-dev" in models


def test_xai_api_key_picker_merges_models_dev_when_live_unavailable():
    """Without a live /v1/models hit, xai uses the models.dev preferred path."""
    top = _PROVIDER_MODELS["xai-oauth"][0]
    mdev = ["grok-build-0.1", "grok-new-from-models-dev", top]
    with (
        patch(
            "hermes_cli.auth.resolve_api_key_provider_credentials",
            side_effect=Exception("no key"),
        ),
        patch("agent.models_dev.list_agentic_models", return_value=mdev) as mocked,
    ):
        models = provider_model_ids("xai")

    mocked.assert_called()
    assert "grok-new-from-models-dev" in models
    assert models[0] == top


def test_xai_pin_survives_when_top_model_only_in_extras():
    """If models.dev omits the curated top model, curated extras + finalize still pin it."""
    top = _PROVIDER_MODELS["xai-oauth"][0]
    mdev = ["grok-build-0.1", "grok-new-from-models-dev"]
    with patch("agent.models_dev.list_agentic_models", return_value=mdev):
        models = provider_model_ids("xai-oauth")

    assert models[0] == top


def test_xai_catalog_leads_with_grok_5_beta():
    """Grok 5 (closed beta) is pinned first on both xAI rows, before models.dev/live list it."""
    assert "grok-5-beta" in _PROVIDER_MODELS["xai-oauth"]
    assert "grok-5-beta" in _PROVIDER_MODELS["xai"]
    assert _PROVIDER_MODELS["xai-oauth"][0] == "grok-5-beta"
    assert _PROVIDER_MODELS["xai"][0] == "grok-5-beta"
    mdev = ["grok-4.6", "grok-build-0.1", "grok-new-from-models-dev"]
    with (
        patch(
            "hermes_cli.auth.resolve_api_key_provider_credentials",
            side_effect=Exception("no key"),
        ),
        patch("agent.models_dev.list_agentic_models", return_value=mdev),
    ):
        for provider in ("xai-oauth", "xai"):
            models = provider_model_ids(provider)
            assert models[0] == "grok-5-beta", provider
            for kept in ("grok-4.6", "grok-4.5", "grok-composer-2.5-fast"):
                assert kept in models, (provider, kept)


def test_model_command_grok_5_beta_resolves_to_xai_oauth(monkeypatch):
    """`/model grok-5-beta` picks the OAuth xAI row and validates as a listed model."""
    monkeypatch.setattr("hermes_cli.models.cached_provider_model_ids", lambda provider, **_: [])
    monkeypatch.setattr("hermes_cli.models._find_openrouter_slug", lambda name: None)
    monkeypatch.setattr("hermes_cli.models_detect.provider_has_credentials", lambda p: p == "xai-oauth")

    assert detect_provider_for_model("grok-5-beta", "nous") == ("xai-oauth", "grok-5-beta")
    with patch("agent.models_dev.list_agentic_models", return_value=[]):
        verdict = validate_requested_model("grok-5-beta", "xai-oauth")
    assert verdict["accepted"] is True
    assert verdict["recognized"] is True


def test_grok_5_beta_metadata_does_not_crash(monkeypatch):
    """Vendor-documented limits and reasoning ladder resolve offline, without fast-mode tiering."""
    import agent.model_metadata as mm
    from agent.models_dev import get_model_capabilities
    from agent.reasoning_timeouts import get_reasoning_stale_timeout_floor

    monkeypatch.setattr(mm, "fetch_endpoint_model_metadata", lambda *a, **k: {"grok-5-beta": {}})
    monkeypatch.setattr(mm, "get_cached_context_length", lambda *a, **k: None)

    assert mm.get_model_context_length(
        "grok-5-beta", base_url="https://relay.example/v1", provider="custom"
    ) == 576_000
    assert mm._stale_pre_catalog_cache_entry("grok-5-beta", 131_072) is True
    assert mm.grok_supports_reasoning_effort("grok-5-beta") is True
    assert mm.is_grok_5_family("grok-5-beta") is True
    assert mm.is_grok_5_family("x-ai/grok-5-beta") is True
    assert mm.is_grok_5_family("grok-5-pro") is False
    assert mm.is_grok_46_family("grok-5-beta") is False
    assert get_reasoning_stale_timeout_floor("grok-5-beta") == 300

    caps = get_model_capabilities("xai-oauth", "grok-5-beta", config={})
    assert caps is not None
    assert caps.context_window == 576_000
    assert caps.max_output_tokens == 128_000
    assert caps.supports_reasoning is True

    assert model_supports_fast_mode("grok-5-beta") is False
    assert resolve_fast_mode_overrides("grok-5-beta", provider="xai") is None
