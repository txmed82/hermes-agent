"""Delegation with no usable credential on its provider uses the route's own fallback_providers.

Live incident (2026-12-17): ``delegation.provider: google-ai-ultra`` with a dead pool resolved to
OpenRouter and every child ran there. The resolver now refuses (typed ``AuthError``), and the
delegation route walks its declared chain (default profile: spark) instead of failing the task.
"""
from unittest.mock import patch

import pytest

from agent.subagents.routes import resolve_task_routes, route_for_config
from hermes_cli.auth import AuthError
from run_agent import AIAgent

ULTRA = "google-ai-ultra"
SPARK = {"provider": "deepseek", "model": "deepseek-flash"}  # stands in for the spark named provider
LAST = {"provider": "zai", "model": "glm-5"}


def _resolver(*, primary_error, dead=()):
    def resolve(*, requested=None, target_model=None, **_):
        if requested == ULTRA:
            raise primary_error
        if requested in dead:
            raise AuthError(f"No usable credentials for provider '{requested}'", provider=requested)
        return {"provider": requested, "base_url": f"https://{requested}.example/v1", "api_key": "test",
                "api_mode": "chat_completions", "model": target_model}
    return resolve


def _routes(cfg, resolver):
    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
        patch("hermes_cli.runtime_provider.resolve_runtime_provider", side_effect=resolver),
    ):
        parent = AIAgent(api_key="test", provider="custom", model="parent", base_url="https://parent.example/v1",
                         quiet_mode=True, skip_context_files=True, skip_memory=True)
        try:
            routes, error = resolve_task_routes([{"goal": "reply once"}], cfg, parent)
            internal = None
            try:
                internal = route_for_config(cfg, parent)
            except ValueError as exc:
                internal = exc
        finally:
            parent.close()
    assert not error
    return routes[0], internal


def _cfg(chain):
    return {"provider": ULTRA, "model": "gemini-4-neon", "reasoning_effort": "low", "fallback_providers": chain}


def test_dead_primary_uses_the_first_declared_backup():
    route, internal = _routes(_cfg([SPARK, LAST]), _resolver(primary_error=AuthError("no creds", provider=ULTRA)))
    assert not route.error
    assert (route.creds["provider"], route.creds["model"]) == ("deepseek", "deepseek-flash")
    assert route.routing_cfg["fallback_providers"] == [LAST]  # the rest of the chain stays behind it
    assert route.routing_cfg["reasoning_effort"] == "low"  # the route's own settings are kept
    assert (internal.creds["provider"], internal.routing_cfg["fallback_providers"]) == ("deepseek", [LAST])


def test_unusable_backup_is_skipped():
    route, _ = _routes(_cfg([SPARK, LAST]),
                       _resolver(primary_error=AuthError("no creds", provider=ULTRA), dead=("deepseek",)))
    assert route.creds["provider"] == "zai" and route.routing_cfg["fallback_providers"] == []


def test_no_usable_entry_fails_the_task_with_the_primary_error():
    route, internal = _routes(_cfg([SPARK]),
                              _resolver(primary_error=AuthError("no creds", provider=ULTRA), dead=("deepseek",)))
    assert route.error and "google-ai-ultra" in route.error and "no creds" in route.error
    assert isinstance(internal, ValueError)


@pytest.mark.parametrize("chain", [None, []])
def test_no_declared_chain_fails_closed(chain):
    cfg = _cfg(chain)
    if chain is None:
        cfg.pop("fallback_providers")
    route, _ = _routes(cfg, _resolver(primary_error=AuthError("no creds", provider=ULTRA)))
    assert route.error and "no creds" in route.error


def test_misconfiguration_is_not_rerouted():
    route, _ = _routes(_cfg([SPARK]), _resolver(primary_error=ValueError("Unknown provider 'google-ai-ultra'")))
    assert route.error and "Unknown provider" in route.error


def test_profile_route_uses_its_own_chain_when_its_primary_is_dead(tmp_path):
    import contextlib

    from agent.subagents import routes

    cfg = {"model": {"provider": ULTRA, "default": "gemini-4-neon"}, "fallback_providers": [SPARK, LAST]}
    with (
        patch.object(routes, "delegated_profile_scope", lambda _home: contextlib.nullcontext()),
        patch.object(routes, "_refuse_under_worker_snapshot", lambda _home: None),
        patch.object(routes, "_profile_model_request",
                     lambda _cfg: {"target_model": "gemini-4-neon", "requested": ULTRA}),
        patch("hermes_cli.config.load_config_readonly", return_value=cfg),
        patch("hermes_cli.runtime_provider.resolve_runtime_provider",
              side_effect=_resolver(primary_error=AuthError("no creds", provider=ULTRA))),
    ):
        route = routes._profile_route(tmp_path)
    assert (route.creds["provider"], route.creds["model"]) == ("deepseek", "deepseek-flash")
    assert route.routing_cfg["fallback_providers"] == [LAST]
