"""A named provider with no usable credential must never be resolved as OpenRouter.

Live incident (2026-12-17): the ``google-ai-ultra`` plugin provider's credential pool held only a dead
entry, the ladder fell through every rung, and the OpenRouter rung answered with ``OPENROUTER_API_KEY``:
turns configured for Ultra were silently billed to OpenRouter. The resolver now raises a typed
``AuthError`` so the configured ``fallback_providers`` chain answers instead.
"""

import pytest

from hermes_cli import runtime_provider as rp
from hermes_cli.auth import AuthError, ProviderConfig

ULTRA = "fixture-ultra"  # stands in for the user-installed google-ai-ultra OAuth plugin


@pytest.fixture
def dead_oauth_plugin_provider(monkeypatch):
    """An ``oauth_external`` plugin provider whose pool has no usable entry, with an OpenRouter key present."""
    monkeypatch.setitem(rp.PROVIDER_REGISTRY, ULTRA, ProviderConfig(id=ULTRA, name="Fixture Ultra",
                                                                    auth_type="oauth_external"))
    monkeypatch.setattr(rp, "_get_model_config", lambda: {"provider": ULTRA, "default": "neon"})
    monkeypatch.setattr(rp, "choose_pool_key", lambda *a, **k: None)  # every entry dead or benched
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-" + "fixture-key-1234567890")


def test_empty_pool_raises_instead_of_resolving_openrouter(dead_oauth_plugin_provider):
    with pytest.raises(AuthError, match="No usable credentials for provider 'fixture-ultra'") as exc_info:
        rp.resolve_runtime_provider(requested=ULTRA, target_model="neon")
    # Upstream v1.1.2 refuses an unresolved selected provider itself (_require_selected_provider).
    assert exc_info.value.code == "missing_credentials"
    assert exc_info.value.provider == ULTRA


def test_empty_pool_walks_the_configured_chain_not_openrouter(dead_oauth_plugin_provider, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fixture-" + "deepseek-key-123456")
    config = {"model": {"provider": ULTRA, "default": "neon"},
              "fallback_providers": [{"provider": "deepseek", "model": "deepseek-flash"}]}

    runtime, entry = rp.resolve_runtime_with_fallback(config, requested=ULTRA, target_model="neon")

    assert entry == {"provider": "deepseek", "model": "deepseek-flash"}
    assert runtime["provider"] == "deepseek"
    assert "openrouter.ai" not in runtime["base_url"]


def test_empty_pool_without_a_chain_fails_with_the_clear_error(dead_oauth_plugin_provider):
    with pytest.raises(AuthError, match="No usable credentials for provider 'fixture-ultra'"):
        rp.resolve_runtime_with_fallback({"model": {"provider": ULTRA}}, requested=ULTRA, target_model="neon")


@pytest.mark.parametrize("requested", ["openrouter", "auto"])
def test_openrouter_and_auto_keep_the_terminal_rung(requested, monkeypatch):
    monkeypatch.setattr(rp, "_get_model_config", dict)
    monkeypatch.setattr(rp, "choose_pool_key", lambda *a, **k: None)
    monkeypatch.setattr(rp, "resolve_provider", lambda *a, **k: "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-" + "fixture-key-1234567890")

    runtime = rp.resolve_runtime_provider(requested=requested)

    assert runtime["provider"] == "openrouter"
