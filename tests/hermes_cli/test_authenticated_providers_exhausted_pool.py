"""Regression test for #45759.

An all-exhausted credential pool holds entries but no *usable* credential.
``list_authenticated_providers`` must not treat such a provider as
authenticated -- otherwise an aggregator whose quota is spent gets matched
during no-provider ``/model`` resolution, wins the model name, and sticks as
the session provider (the "sticky provider fallback pollution" bug).
"""

import pytest


class _FakePool:
    def __init__(self, available: bool):
        self._available = available

    def has_credentials(self) -> bool:
        # The pool still holds entries...
        return True

    def has_available(self, **_kwargs) -> bool:
        # ...but none of them are usable when exhausted/dead.
        return self._available


def _patch_opencode_pool(monkeypatch, *, available: bool):
    """Make the opencode-go aggregator look configured but with a pool whose
    only credential is (un)available, depending on ``available``."""
    from hermes_cli import auth
    import agent.credential_pool as cp

    monkeypatch.setattr(
        auth,
        "_load_auth_store",
        lambda: {
            "version": 1,
            "providers": {},
            "active_provider": None,
            "credential_pool": {"opencode-go": {"entries": [{"id": "x"}]}},
        },
    )
    monkeypatch.setattr(
        cp,
        "load_pool",
        lambda provider: _FakePool(available if provider == "opencode-go" else True),
    )


@pytest.fixture(autouse=True)
def _strip_provider_env(monkeypatch):
    """Don't let real provider keys in the environment authenticate providers
    through a different code path than the pool gate under test."""
    import os

    for key in list(os.environ):
        if "OPENCODE" in key or key.endswith("_API_KEY"):
            monkeypatch.delenv(key, raising=False)


def test_exhausted_pool_provider_is_not_authenticated(monkeypatch):
    """The fix: an exhausted pool is NOT authenticated. Fails on main, where
    the gate accepted any stored pool entry regardless of usability."""
    from hermes_cli.model_switch import get_authenticated_provider_slugs

    _patch_opencode_pool(monkeypatch, available=False)
    slugs = get_authenticated_provider_slugs(current_provider="alibaba")
    assert "opencode-go" not in slugs


def test_opaque_legacy_pool_value_stays_visible(monkeypatch):
    """Legacy token-style auth-store values have no parsed pool entries."""
    from hermes_cli.model_switch_providers import _credential_pool_is_usable

    monkeypatch.setattr(
        "agent.credential_pool.load_pool",
        lambda _provider: type(
            "EmptyPool",
            (),
            {
                "has_credentials": lambda self: False,
                "has_available": lambda self: False,
            },
        )(),
    )

    assert _credential_pool_is_usable("opencode-go", raw_pool_present=True)


def test_picker_shows_exhausted_pool_provider(monkeypatch):
    """The interactive picker must include providers whose credential pool
    entries are all exhausted, so the user can still switch to a different
    model under the same provider."""
    from hermes_cli.model_switch_providers import list_picker_providers

    _patch_opencode_pool(monkeypatch, available=False)
    providers = list_picker_providers(
        current_provider="alibaba",
        user_providers={},
        custom_providers=[],
    )
    slugs = [p["slug"] for p in providers]
    assert "opencode-go" in slugs, (
        "Picker must show exhausted-pool providers so the user can select "
        "a different model under the same provider"
    )


def _write_auth(path, providers):
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"version": 1, "providers": providers, "credential_pool": {}}))


@pytest.fixture
def _root_with_profile(tmp_path, monkeypatch):
    """A real root + named-profile layout: HERMES_HOME=<root>/profiles/tng, whose own auth.json
    holds no providers (OAuth logins live only in the root store)."""
    from hermes_cli import auth

    root = tmp_path / "hermes-root"
    profile = root / "profiles" / "tng"
    profile.mkdir(parents=True)
    (root / "config.yaml").write_text("{}\n")
    (profile / "config.yaml").write_text("{}\n")
    _write_auth(profile / "auth.json", {})
    monkeypatch.setenv("HERMES_HOME", str(profile))
    monkeypatch.setattr(auth, "_global_auth_store_cache", None, raising=False)
    yield root, profile
    monkeypatch.setattr(auth, "_global_auth_store_cache", None, raising=False)


def test_profile_store_falls_back_to_root_providers(_root_with_profile):
    """A provider logged in only at the global root counts as held in a named profile, the same
    per-provider fallback ``_load_provider_state`` gives the runtime. Without it the model picker
    dropped Nous from every named profile whose pool entry was exhausted."""
    from hermes_cli.auth import _global_auth_file_path
    from hermes_cli.model_switch_providers import _auth_store_has_provider

    root, _profile = _root_with_profile
    assert _global_auth_file_path() == root / "auth.json"
    _write_auth(root / "auth.json", {"nous": {"access_token": "t"}})

    assert _auth_store_has_provider("nous") is True
    assert _auth_store_has_provider("openai-codex") is False


def test_profile_store_without_root_login_is_false(_root_with_profile):
    """Neither the profile nor the root holds the provider: not authenticated (and a missing
    root store reads as empty)."""
    from hermes_cli.model_switch_providers import _auth_store_has_provider

    root, _profile = _root_with_profile
    assert _auth_store_has_provider("nous") is False
    _write_auth(root / "auth.json", {})
    assert _auth_store_has_provider("nous") is False


def test_root_fallback_never_writes_root_store(_root_with_profile):
    """The fallback is read-only: the root file's bytes are untouched by the check."""
    from hermes_cli.model_switch_providers import _auth_store_has_provider

    root, _profile = _root_with_profile
    _write_auth(root / "auth.json", {"nous": {"access_token": "t"}})
    before = (root / "auth.json").read_bytes()
    assert _auth_store_has_provider("nous") is True
    assert (root / "auth.json").read_bytes() == before


def test_non_dict_profile_entry_is_a_miss(_root_with_profile):
    """Same rule as ``_load_provider_state``: a non-dict profile value does not count as a login
    and falls through to the root store."""
    from hermes_cli.model_switch_providers import _auth_store_has_provider

    root, profile = _root_with_profile
    _write_auth(profile / "auth.json", {"nous": None})
    _write_auth(root / "auth.json", {})
    assert _auth_store_has_provider("nous") is False
    _write_auth(root / "auth.json", {"nous": {"access_token": "t"}})
    assert _auth_store_has_provider("nous") is True


def test_default_mode_reads_only_its_own_store(_root_with_profile, monkeypatch):
    """In default mode (HERMES_HOME is the root) there is no global fallback path."""
    from hermes_cli.auth import _global_auth_file_path
    from hermes_cli.model_switch_providers import _auth_store_has_provider

    root, profile = _root_with_profile
    monkeypatch.setenv("HERMES_HOME", str(root))
    _write_auth(root / "auth.json", {})
    _write_auth(profile / "auth.json", {"nous": {"access_token": "t"}})
    assert _global_auth_file_path() is None
    assert _auth_store_has_provider("nous") is False
    _write_auth(root / "auth.json", {"nous": {"access_token": "t"}})
    assert _auth_store_has_provider("nous") is True
