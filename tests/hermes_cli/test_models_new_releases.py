"""A model launched after the last code edit shows up in the subscription pickers by itself."""

import json

import pytest

from agent import models_dev
from hermes_cli import codex_models
from hermes_cli import models as M
from hermes_cli.model_switch_providers import _live_or_curated_ids
from hermes_cli.models_catalog_static import CuratedFallbackModels
from hermes_cli.models_new_releases import with_new_releases


def _row(released, *, tool_call=True, **extra):
    return {"release_date": released, "tool_call": tool_call, "modalities": {"output": ["text"]}, **extra}


REGISTRY = {
    "anthropic": {"models": {
        "claude-opus-5-6": _row("2026-12-21"),
        "claude-opus-5-7": _row("2027-02-01"),
        "claude-opus-5-8": _row("2027-03-01", status="beta"),
        "claude-3-opus": _row("2024-02-29"),
    }},
    "openai": {"models": {
        "gpt-6-sol": _row("2026-09-22"),
        "gpt-6.4-sol": _row("2027-02-01"),
        "gpt-6.4-sol-healthcare": _row("2027-02-01"),
    }},
    "google": {"models": {
        "gemini-3.8-flash": _row("2026-09-02"),
        "gemini-4-argon": _row("2026-10-13", status="deprecated"),
        "gemini-4-neon": _row("2026-11-18"),
        "gemini-4-xenon": _row("2027-02-01"),
        "gemini-5-flash-tts": _row("2027-02-01"),
        "gemini-embedding-3": _row("2027-02-01", tool_call=False),
        "gemini-5-flash-image": _row("2027-02-01"),
        "gemma-5-31b-it": _row("2027-02-01"),
    }},
}
ULTRA = ["gemini-4-neon", "gemini-flash-lite-latest"]


@pytest.fixture(autouse=True)
def registry(monkeypatch):
    """The on-disk registry copy; asking it for the network fails the test."""
    def fetch(force_refresh=False, *, allow_network=True):
        assert not allow_network, "the picker must not wait on models.dev"
        return REGISTRY
    monkeypatch.setattr(models_dev, "fetch_models_dev", fetch)


@pytest.mark.parametrize("live", [None, ["claude-opus-5-6"]])
def test_new_claude_is_listed_with_and_without_a_live_answer(monkeypatch, live):
    monkeypatch.setattr(M, "_fetch_anthropic_models", lambda **_kw: live)
    rows = M.provider_model_ids("anthropic")
    assert "claude-opus-5-7" in rows
    assert set(M._PROVIDER_MODELS["anthropic"]) <= set(rows)
    assert "claude-3-opus" not in rows and "claude-opus-5-8" not in rows  # retired; not released yet
    assert isinstance(rows, CuratedFallbackModels) is (live is None)  # an outage row must keep expiring early


def test_relay_catalog_gets_no_registry_rows(monkeypatch):
    """A configured relay lists what the relay serves."""
    monkeypatch.setattr("hermes_cli.runtime_provider.anthropic_catalog_route",
                        lambda _cfg: {"base_url": "https://relay.example", "api_key": "k"})
    for live in (["claude-opus-5-6"], None):
        monkeypatch.setattr(M, "_fetch_anthropic_models", lambda _live=live, **_kw: _live)
        assert "claude-opus-5-7" not in M.provider_model_ids("anthropic")


def test_new_gemini_on_the_ultra_plan_is_listed_and_older_registry_models_are_not():
    """The Ultra endpoint answers 400 for models its own list left out, so only newer ones are added."""
    assert with_new_releases("google-ai-ultra", ULTRA) == [*ULTRA, "gemini-4-xenon"]


def test_new_gpt_comes_from_the_live_codex_catalog_only(monkeypatch):
    """The account catalog is complete: any id outside it answers 400, so the registry adds nothing."""
    monkeypatch.setattr("hermes_cli.auth.resolve_codex_catalog_credentials", lambda: ("token", ""))
    monkeypatch.setattr("hermes_cli.auth._codex_access_token_is_expiring", lambda *_a: False)
    monkeypatch.setattr(codex_models, "_fetch_models_from_api", lambda *_a, **_kw: ["gpt-6.4-astra", "gpt-6-sol"])
    rows = M.provider_model_ids("openai-codex")
    assert "gpt-6.4-astra" in rows
    assert not any(m.startswith("gpt-6.4-sol") for m in rows)


def test_cold_picker_read_lists_new_releases_without_waiting(monkeypatch):
    """The GUI read path with no usable cache row: static list plus new releases, refresh in the background."""
    spawned = []
    monkeypatch.setattr(M, "_spawn_swr_refresh", lambda key, *_a: spawned.append(key))
    monkeypatch.setattr(M, "provider_model_ids", lambda *_a, **_kw: pytest.fail("blocked on a live fetch"))
    rows = _live_or_curated_ids("anthropic", {"anthropic": ["claude-opus-5-6"]}, non_blocking=True)
    assert rows == ["claude-opus-5-6", "claude-opus-5-7"]
    assert spawned == ["anthropic"]


def test_failed_refresh_keeps_serving_the_last_live_catalog(monkeypatch):
    monkeypatch.setattr(M, "_fetch_anthropic_models", lambda **_kw: ["claude-opus-5-6", "claude-account-only-1"])
    assert "claude-account-only-1" in M.cached_provider_model_ids("anthropic", force_refresh=True)
    monkeypatch.setattr(M, "_fetch_anthropic_models", lambda **_kw: None)
    assert "claude-account-only-1" in M.cached_provider_model_ids("anthropic", force_refresh=True)


@pytest.mark.parametrize("broken", [{}, {"anthropic": None}, {"anthropic": {"models": []}}, RuntimeError("corrupt")])
def test_unusable_registry_leaves_the_list_alone(monkeypatch, broken):
    def fetch(*_a, **_kw):
        if isinstance(broken, Exception):
            raise broken
        return broken
    monkeypatch.setattr(models_dev, "fetch_models_dev", fetch)
    assert with_new_releases("anthropic", ["claude-opus-5-6"]) == ["claude-opus-5-6"]


def test_dated_snapshot_is_hidden_only_beside_its_alias():
    rows = ["claude-haiku-4-5", "claude-haiku-4-5-20251001", "claude-opus-4-5-20251101"]
    assert with_new_releases("anthropic", rows) == ["claude-haiku-4-5", "claude-opus-4-5-20251101"]
    assert with_new_releases("openai-codex", ["gpt-6-sol-2026-09-22", "gpt-6-sol"]) == ["gpt-6-sol"]


def test_non_chat_ids_from_a_live_catalog_are_hidden():
    rows = ["gpt-6-sol", "gpt-6-tts", "text-embedding-4", "gpt-image-3", "gpt-live-1"]
    assert with_new_releases("openai-codex", rows) == ["gpt-6-sol", "gpt-live-1"]


def test_other_providers_are_untouched():
    rows = ["claude-haiku-4-5", "claude-haiku-4-5-20251001"]
    assert with_new_releases("openrouter", rows) is rows


def test_static_fallback_lists_opus_56():
    assert "claude-opus-5-6" in M._PROVIDER_MODELS["anthropic"]


def test_profile_using_the_root_login_shares_the_root_cache_row(tmp_path, monkeypatch):
    """Profiles share one catalog cache file. A profile without its own login uses the root's, so both must
    compute the same key; otherwise each picker open throws away the catalog the other just fetched."""
    root = tmp_path / "root"
    profile = root / "profiles" / "work"
    profile.mkdir(parents=True)
    login = [{"id": "a", "auth_type": "oauth", "access_token": "x"}]
    (root / "auth.json").write_text(json.dumps({"credential_pool": {"anthropic": login}}))
    monkeypatch.setenv("HERMES_HOME", str(root))
    at_root = M._credential_fingerprint("anthropic")
    monkeypatch.setenv("HERMES_HOME", str(profile))
    assert M._credential_fingerprint("anthropic") == at_root  # no auth.json at all
    (profile / "auth.json").write_text(json.dumps({"credential_pool": {"nous": [{"id": "n"}]}}))
    assert M._credential_fingerprint("anthropic") == at_root  # logins for other providers only
    (profile / "auth.json").write_text(json.dumps({"credential_pool": {"anthropic": {"not": "a list"}}}))
    assert M._credential_fingerprint("anthropic") == at_root  # the runtime treats a malformed pool as none
    (profile / "auth.json").write_text(json.dumps({"credential_pool": {"anthropic": [{"id": "b"}]}}))
    assert M._credential_fingerprint("anthropic") != at_root  # its own login still gets its own row
