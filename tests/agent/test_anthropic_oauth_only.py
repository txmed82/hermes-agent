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
