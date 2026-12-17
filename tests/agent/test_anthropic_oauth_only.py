"""This install signs in to Claude with OAuth only: ANTHROPIC_API_KEY is never a credential,
and no message tells the user to set one."""

from agent.turn_recovery import _print_anthropic_401_diagnostics
from hermes_cli import runtime_provider as rp
from hermes_cli.auth import PROVIDER_REGISTRY


def test_registry_and_provider_profile_do_not_list_the_api_key():
    assert "ANTHROPIC_API_KEY" not in PROVIDER_REGISTRY["anthropic"].api_key_env_vars
    assert set(PROVIDER_REGISTRY["anthropic"].api_key_env_vars) == {"ANTHROPIC_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN"}
    from providers import get_provider_profile
    profile = get_provider_profile("anthropic")
    assert "ANTHROPIC_API_KEY" not in profile.env_vars


def test_missing_login_message_points_to_oauth_not_an_api_key():
    msg = rp._NO_ANTHROPIC_CREDENTIALS_MSG
    assert "hermes auth add anthropic" in msg
    assert "ANTHROPIC_API_KEY" not in msg and "ANTHROPIC_TOKEN" not in msg


def test_401_diagnostics_do_not_suggest_an_api_key(monkeypatch):
    lines = []
    monkeypatch.setattr("agent.turn_recovery._plines", lambda _agent, *ls: lines.extend(ls))
    _print_anthropic_401_diagnostics(object(), None)
    text = "\n".join(lines)
    assert "hermes auth add anthropic" in text
    assert "ANTHROPIC_API_KEY" not in text


def test_host_derived_key_never_reads_the_anthropic_api_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-ignored")
    assert rp._host_derived_api_key("https://api.anthropic.com/v1") == ""


def test_a_persisted_env_api_key_row_is_dropped_not_rehydrated(tmp_path, monkeypatch):
    """An older build wrote an env:ANTHROPIC_API_KEY row to auth.json; with the key still in the
    environment it must not come back as a selectable Anthropic credential."""
    import json
    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-ignored-key")
    for var in ("ANTHROPIC_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    (home / "auth.json").write_text(json.dumps({"version": 1, "providers": {}, "credential_pool": {"anthropic": [
        {"id": "envrow", "source": "env:ANTHROPIC_API_KEY", "auth_type": "api_key", "access_token": "",
         "priority": 0, "label": "ANTHROPIC_API_KEY", "request_count": 0}]}}))
    monkeypatch.setattr("hermes_cli.auth.is_provider_explicitly_configured", lambda pid: True)
    monkeypatch.setattr("agent.anthropic_credentials.read_hermes_oauth_credentials", lambda: None)
    monkeypatch.setattr("agent.anthropic_credentials.read_claude_code_credentials", lambda: None)
    from agent.credential_pool import load_pool
    pool = load_pool("anthropic")
    assert all(entry.source != "env:ANTHROPIC_API_KEY" for entry in pool.entries())
    assert all(entry.access_token != "sk-ant-api03-ignored-key" for entry in pool.entries())
