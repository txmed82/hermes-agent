"""A session's stored route only comes back on resume when it is in the profile's own model chain,
and a resume never mints a second row for a session id another profile already owns.

Both came out of one incident (2026-12-21): Aetna's Bot Chat id also existed in the default
profile's store (a row minted there by an unscoped resume), so the desktop resumed it on default,
with default's skills, a stale Nous DeepSeek route (no credits) and a runtime that never saw the
turns Colin sent from Pantheon.
"""
import sqlite3
import types

import pytest

from tui_gateway import server

AETNA_CFG = {
    "model": {"provider": "openai-codex", "default": "gpt-6-luna"},
    "fallback_providers": [{"provider": "spark", "model": "GLM-5.3-Flash"}],
    "providers": {"spark": {"base_url": "http://spark.invalid/v1"}},
}


@pytest.fixture
def aetna_cfg(monkeypatch):
    monkeypatch.setattr(server, "_load_cfg", lambda: AETNA_CFG)
    monkeypatch.setattr(server, "_is_routable_provider", lambda _p: True)
    return AETNA_CFG


def test_route_outside_the_profile_chain_is_dropped(aetna_cfg):
    row = {"model": "deepseek/deepseek-v4.1-flash-1017", "billing_provider": "nous",
           "model_config": {"model": "deepseek/deepseek-v4.1-flash-1017", "provider": "nous",
                            "base_url": "https://inference-api.nousresearch.com/v1",
                            "api_mode": "chat_completions", "reasoning_config": {"enabled": True, "effort": "high"}}}
    # The route goes; the chat's own reasoning preference stays.
    assert server._stored_session_runtime_overrides(row) == {
        "reasoning_config_override": {"enabled": True, "effort": "high"}}
    # Same for any hosted provider the chain does not name (Aetna never runs on Claude), alias or not.
    for stored in ("anthropic", "claude"):
        assert server._stored_session_runtime_overrides(
            {"model": "claude-opus-5-5", "model_config": {"model": "claude-opus-5-5", "provider": stored}}) == {}


def test_route_on_a_chain_provider_is_restored(aetna_cfg):
    # A pick of another model on the profile's own provider is still the chat's own choice.
    ov = server._stored_session_runtime_overrides(
        {"model": "gpt-6.3-astra", "model_config": {"model": "gpt-6.3-astra", "provider": "openai-codex"}})
    assert ov["model_override"]["model"] == "gpt-6.3-astra"
    assert ov["provider_override"] == "openai-codex"
    # The chain's fallback provider counts as configured, and so does any endpoint the profile defines
    # itself (a custom identity, a local llama.cpp runtime): those are the user's own servers.
    for stored in ("spark", "custom", "custom:spark", "custom:other-box", "llamacpp"):
        ov = server._stored_session_runtime_overrides(
            {"model": "GLM-5.3-Flash", "model_config": {"model": "GLM-5.3-Flash", "provider": stored}})
        assert ov["model_override"]["model"] == "GLM-5.3-Flash", stored


def test_provider_alias_of_a_chain_entry_is_restored(monkeypatch):
    cfg = {"model": {"provider": "anthropic", "default": "claude-opus-5-5"}}
    monkeypatch.setattr(server, "_load_cfg", lambda: cfg)
    monkeypatch.setattr(server, "_is_routable_provider", lambda _p: True)
    ov = server._stored_session_runtime_overrides(
        {"model": "claude-fable-5-2", "model_config": {"model": "claude-fable-5-2", "provider": "claude"}})
    assert ov["model_override"]["model"] == "claude-fable-5-2"


def test_no_configured_provider_keeps_the_stored_route(monkeypatch):
    # `model.provider: auto` (or none) names no chain to compare against: the old behaviour holds.
    monkeypatch.setattr(server, "_load_cfg", lambda: {"model": {"provider": "auto", "default": "x"}})
    monkeypatch.setattr(server, "_is_routable_provider", lambda _p: True)
    ov = server._stored_session_runtime_overrides(
        {"model": "deepseek/deepseek-v4.1-flash-1017", "model_config": {"provider": "nous"}})
    assert ov["provider_override"] == "nous"


def test_explicit_bot_chat_composer_pick_is_kept(aetna_cfg):
    # A canonical Bot Chat's explicit composer pick (made while the profile ran today's model) is the
    # user's choice, not a stale route, even on a provider outside the chain.
    row = {"title": "Bot Chat", "model": "gemini-4-neon", "model_config": {
        "follow_profile_config": True, "model": "gemini-4-neon", "provider": "google-ai-ultra",
        "composer_override_profile": {"model": "gpt-6-luna", "provider": "openai-codex"}}}
    ov = server._stored_session_runtime_overrides(row)
    assert ov["model_override"]["model"] == "gemini-4-neon"
    assert ov["provider_override"] == "google-ai-ultra"


def _store(path, *ids):
    path.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path / "state.db")
    con.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY)")
    con.executemany("INSERT INTO sessions (id) VALUES (?)", [(i,) for i in ids])
    con.commit()
    con.close()


@pytest.fixture
def three_profiles(tmp_path, monkeypatch):
    import hermes_constants
    root = tmp_path / "root"
    _store(root, "20261101_000000_aaaaaa")
    for name, ids in (("aetna", ("20261026_081624_e8a9bc",)), ("tng", ())):
        (root / "profiles" / name).mkdir(parents=True)
        (root / "profiles" / name / "config.yaml").write_text("model: {}\n")
        _store(root / "profiles" / name, *ids)
    (root / "profiles" / "broken").mkdir()
    (root / "profiles" / "broken" / "config.yaml").write_text("model: {}\n")
    (root / "profiles" / "broken" / "state.db").write_text("not a database")
    monkeypatch.setattr(hermes_constants, "get_default_hermes_root", lambda: root)
    monkeypatch.setattr(hermes_constants, "get_hermes_home", lambda: root)
    return root


def test_store_path_with_uri_metacharacters_is_probed(tmp_path, monkeypatch):
    import hermes_constants
    root = tmp_path / "odd?#%root"
    _store(root, "20261102_000000_cccccc")
    (root / "profiles" / "aetna").mkdir(parents=True)
    (root / "profiles" / "aetna" / "config.yaml").write_text("model: {}\n")
    monkeypatch.setattr(hermes_constants, "get_default_hermes_root", lambda: root)
    monkeypatch.setattr(hermes_constants, "get_hermes_home", lambda: root)
    assert server._other_profile_store_holding_key("20261102_000000_cccccc", root / "profiles" / "aetna") == "default"


def test_other_profile_store_holding_key(three_profiles):
    root = three_profiles
    # Asked from the launch (default) store: aetna owns it; an unreadable store is skipped.
    assert server._other_profile_store_holding_key("20261026_081624_e8a9bc", None) == "aetna"
    # Asked from aetna itself: no OTHER store holds it.
    assert server._other_profile_store_holding_key("20261026_081624_e8a9bc", root / "profiles" / "aetna") == ""
    assert server._other_profile_store_holding_key("20261101_000000_aaaaaa", root / "profiles" / "tng") == "default"
    assert server._other_profile_store_holding_key("20261201_000000_bbbbbb", None) == ""


def _locate_ctx(target):
    ctx = server._Resume.__new__(server._Resume)
    sessions = types.SimpleNamespace(get=lambda _id: None, get_by_title=lambda _t: None)
    ctx.rid, ctx.target, ctx.lazy, ctx.owns_db, ctx.profile_home, ctx.profile = 1, target, False, False, None, None
    ctx.found, ctx.persistence, ctx.params = None, types.SimpleNamespace(sessions=sessions), {}
    return ctx


def test_resume_does_not_mint_a_duplicate_of_another_profiles_session(monkeypatch):
    minted = []
    monkeypatch.setattr(server, "_find_live_unpersisted", lambda *_a: "")
    monkeypatch.setattr(server, "_any_live_session_claims_key", lambda _t: False)
    monkeypatch.setattr(server, "_resume_materialize_minted", lambda ctx: minted.append(ctx.target))
    monkeypatch.setattr(server, "_other_profile_store_holding_key", lambda _t, _h: "aetna")
    resp = server._resume_locate(_locate_ctx("20261026_081624_e8a9bc"))
    assert resp["error"]["code"] == 4007
    assert minted == []
    # A key no store holds is still materialized (the minted-but-never-persisted recovery).
    monkeypatch.setattr(server, "_other_profile_store_holding_key", lambda _t, _h: "")
    server._resume_locate(_locate_ctx("20261201_000000_bbbbbb"))
    assert minted == ["20261201_000000_bbbbbb"]
