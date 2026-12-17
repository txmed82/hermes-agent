"""A provider profile's quota stop (Google AI Ultra's monthly allowance) advances to the configured chain.

Live incident (2026-12-17): with Ultra out of its monthly third-party allowance, the profile hook
classified the 429 as a non-retryable ``rate_limit`` with ``should_fallback=False``; the turn ended
on "Non-retryable client error" and never tried ``fallback_providers`` (tng: Neon -> xai-oauth grok).
An operator-configured chain is explicit consent, so it now answers, and the exhausted credential is
benched until its reset so later sessions resolve straight to the chain.
"""

import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from providers import get_provider_profile
from providers.base import ProviderProfile
from run_agent import AIAgent

ULTRA = "google-ai-ultra"
# A chat-completions backup keeps the stub response shape simple (tng's real chain is xai-oauth grok-4.7).
BACKUP = {"provider": "deepseek", "model": "deepseek-flash"}


class GeminiAPIError(Exception):
    status_code = 429
    code = "google_allowance_limit"
    response = SimpleNamespace(headers={})


def _allowance_verdict(reason="rate_limit", reset_after_s=None):
    context = {"google_error_kind": "allowance_limit", "pool": "google-ai-ultra-monthly"}
    if reset_after_s:
        context["reset_after_s"] = reset_after_s
    return {"reason": reason, "retryable": False, "should_rotate_credential": False,
            "should_fallback": False, "error_context": context}


def _agent(chain):
    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
        patch("agent.context_compressor.get_model_context_length", return_value=200_000),
    ):
        agent = AIAgent(api_key="test", base_url="https://primary.example/v1", provider=ULTRA, model="gemini-4-neon",
                        quiet_mode=True, skip_context_files=True, skip_memory=True, fallback_model=chain)
    agent.client = MagicMock()
    return agent


def _run(agent, verdict, *, pool=None):
    calls = []

    def send(_kwargs):
        calls.append((agent.provider, agent.model))
        if agent.provider == ULTRA:
            raise GeminiAPIError("You've reached your monthly Google AI Ultra allowance in third-party apps.")
        msg = SimpleNamespace(content="chain-ok", tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")], usage=None)

    agent._credential_pool = pool
    profile = ProviderProfile(name=ULTRA, classify_api_error=lambda *a, **kw: verdict)
    backup_client = MagicMock(base_url="https://api.deepseek.com/v1", api_key="test")
    with (
        patch.object(agent, "_interruptible_api_call", side_effect=send),
        patch("providers.get_provider_profile", side_effect=lambda p: profile if p == ULTRA else get_provider_profile(p)),
        patch("agent.auxiliary_client.resolve_provider_client", return_value=(backup_client, BACKUP["model"])),
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
    ):
        result = agent.run_conversation("Reply with exactly: chain-ok")
    agent.close()
    return calls, result


def _pool():
    return SimpleNamespace(provider=ULTRA, current=lambda: None, mark_exhausted_and_rotate=MagicMock(return_value=None))


def test_monthly_allowance_advances_to_the_configured_chain():
    calls, result = _run(_agent([BACKUP]), _allowance_verdict())
    assert calls == [(ULTRA, "gemini-4-neon"), ("deepseek", "deepseek-flash")]
    assert result["final_response"] == "chain-ok"


def test_monthly_allowance_benches_the_credential_until_the_reset():
    pool = _pool()
    before = time.time()
    _run(_agent([BACKUP]), _allowance_verdict(reset_after_s=7200), pool=pool)
    kwargs = pool.mark_exhausted_and_rotate.call_args.kwargs
    assert kwargs["status_code"] == 429 and kwargs["failure_reason"] == "rate_limit"
    assert before + 7200 <= kwargs["error_context"]["reset_at"] <= time.time() + 7200


def test_unknown_reset_benches_for_the_probe_window():
    from agent.turn_api_error import QUOTA_STOP_UNKNOWN_RESET_BENCH_S

    pool = _pool()
    before = time.time()
    _run(_agent([BACKUP]), _allowance_verdict(), pool=pool)
    reset_at = pool.mark_exhausted_and_rotate.call_args.kwargs["error_context"]["reset_at"]
    assert before + QUOTA_STOP_UNKNOWN_RESET_BENCH_S <= reset_at <= time.time() + QUOTA_STOP_UNKNOWN_RESET_BENCH_S


def test_plan_billing_wall_advances_too():
    calls, result = _run(_agent([BACKUP]), {**_allowance_verdict(reason="billing"), "error_context": {}})
    assert calls[-1] == ("deepseek", "deepseek-flash") and result["final_response"] == "chain-ok"


@pytest.mark.parametrize("named", ["reset_at", "reset_after_s"])
def test_non_ultra_profile_stop_benches_until_its_own_named_reset(named):
    pool = _pool()
    before = time.time()
    context = {"reset_at": time.time() + 900} if named == "reset_at" else {"reset_after_s": 900}
    _run(_agent([BACKUP]), {**_allowance_verdict(reason="billing"), "error_context": context}, pool=pool)
    reset_at = pool.mark_exhausted_and_rotate.call_args.kwargs["error_context"]["reset_at"]
    assert before + 900 <= reset_at <= time.time() + 900


def test_without_a_chain_the_turn_fails_with_the_allowance_error():
    calls, result = _run(_agent(None), _allowance_verdict())
    assert calls == [(ULTRA, "gemini-4-neon")]
    assert result.get("completed") is not True
    assert "monthly Google AI Ultra allowance" in (result.get("final_response") or result.get("error") or "")


@pytest.mark.parametrize("reason", ["auth_permanent", "content_policy_blocked"])
def test_non_quota_profile_stops_stay_closed(reason):
    calls, result = _run(_agent([BACKUP]), {**_allowance_verdict(reason=reason), "error_context": {}})
    assert calls == [(ULTRA, "gemini-4-neon")] and result.get("completed") is not True


def test_independent_plugin_veto_is_not_overridden():
    from agent.error_classifier import FailoverReason

    veto = {"reason": FailoverReason.rate_limit, "retryable": False, "should_fallback": False, "error_context": {}}
    with patch("hermes_cli.plugins.get_plugin_error_classification", return_value=veto):
        calls, _ = _run(_agent([BACKUP]), _allowance_verdict())
    assert calls == [(ULTRA, "gemini-4-neon")]
