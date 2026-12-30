"""A cron run walks its whole fallback chain on credit and quota failures (Colin, 2026-12-21).

The TNG "Monday newsletter" job died on its main model's monthly allowance (429), then on the
first fallback's empty credit balance (402), with nothing after it in the chain. These run the
real conversation loop with the provider calls faked: the run must keep advancing while any
chain entry remains, wait out a short throttle instead of failing, and keep an ordered record
of every route it tried for the owner's failure notice.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.route_attempts import describe_route_attempts, route_attempts
from run_agent import AIAgent

PRIMARY = ("custom", "neon-sim", "https://primary.invalid/v1")
FIRST = {"provider": "custom", "model": "grok-sim", "base_url": "https://first.invalid/v1"}
LAST = {"provider": "custom", "model": "spark-sim", "base_url": "https://last.invalid/v1"}


class _Allowance429(Exception):
    status_code = 429

    def __init__(self):
        super().__init__("Error code: 429 - rate limit exceeded: monthly allowance used up")
        self.response = SimpleNamespace(headers={})
        self.body = {"error": {"message": "rate limit exceeded: monthly allowance used up"}}


class _Credits402(Exception):
    status_code = 402

    def __init__(self):
        message = ("You have run out of credits or need a Grok subscription. Add credits at "
                   "https://grok.com/?_s=usage")
        super().__init__(f"Error code: 402 - {message}")
        self.response = SimpleNamespace(headers={})
        self.body = {"code": "personal-team-blocked:spending-limit", "error": message}


def _reply(text: str):
    msg = SimpleNamespace(content=text, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")], model="m", usage=None)


def _agent(chain, *, platform="cron"):
    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()),
        patch("agent.context_compressor.get_model_context_length", return_value=200_000),
    ):
        agent = AIAgent(
            api_key="primary-key-abcdef12", base_url=PRIMARY[2], provider=PRIMARY[0], model=PRIMARY[1],
            quiet_mode=True, skip_context_files=True, skip_memory=True, fallback_model=chain,
            platform=platform,
        )
    agent.client = MagicMock()
    agent._api_max_retries = 1
    return agent


def _client_for(provider, model=None, explicit_base_url=None, **_kw):
    client = MagicMock()
    client.api_key = "fallback-key-abcdef12"
    client.base_url = explicit_base_url
    client._custom_headers = None
    client.default_headers = None
    return client, model


def _run(agent, fake_call):
    with (
        patch.object(agent, "_interruptible_api_call", side_effect=fake_call),
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
        patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()),
        patch("agent.agent_runtime_helpers.time.sleep"),
        patch("agent.turn_api_error.interruptible_backoff_sleep", return_value=None),
        patch("agent.turn_interrupt_exit.interruptible_backoff_sleep", return_value=None),
        patch("agent.auxiliary_client.resolve_provider_client", side_effect=_client_for),
        patch("hermes_cli.model_normalize.normalize_model_for_provider", side_effect=lambda m, p: m),
        patch("agent.model_metadata.get_model_context_length", return_value=200_000),
    ):
        return agent.run_conversation("write the newsletter")


def test_primary_429_then_first_fallback_402_completes_on_the_next_entry():
    agent = _agent([FIRST, LAST])
    calls = []

    def fake_call(_kwargs):
        calls.append(agent.model)
        if agent.model == PRIMARY[1]:
            raise _Allowance429()
        if agent.model == FIRST["model"]:
            raise _Credits402()
        return _reply("newsletter drafted")

    result = _run(agent, fake_call)

    assert result.get("completed") is True
    assert result["final_response"] == "newsletter drafted"
    assert calls[0] == PRIMARY[1] and calls[-1] == LAST["model"]
    assert FIRST["model"] in calls
    tried = describe_route_attempts(route_attempts(agent))
    assert tried == "custom/neon-sim (rate limited), custom/grok-sim (out of credits)"


def test_the_same_failures_end_the_run_when_no_entry_remains():
    """Control for the test above: with the chain one entry short the run fails, and the record
    names both providers it tried (what the owner's notice reports)."""
    agent = _agent([FIRST])

    def fake_call(_kwargs):
        if agent.model == PRIMARY[1]:
            raise _Allowance429()
        raise _Credits402()

    result = _run(agent, fake_call)

    assert result.get("completed") is not True
    assert result.get("failure_reason") == "billing"
    tried = describe_route_attempts(route_attempts(agent))
    assert tried.startswith("custom/neon-sim (rate limited), custom/grok-sim (out of credits)")


@pytest.mark.parametrize("platform", ["cron", "cli"])
def test_a_chain_longer_than_the_retry_budget_is_walked_to_its_end(platform):
    """Each fallback switch restarts the request; the restart bound used to be the retry budget,
    so a chain with more entries than ``max_retries`` stopped with entries left untried."""
    chain = [{"provider": "custom", "model": f"broke-{i}", "base_url": f"https://broke{i}.invalid/v1"}
             for i in range(3)] + [LAST]
    agent = _agent(chain, platform=platform)

    def fake_call(_kwargs):
        if agent.model == LAST["model"]:
            return _reply("reached the last entry")
        raise _Credits402()

    result = _run(agent, fake_call)

    assert result.get("completed") is True
    assert result["final_response"] == "reached the last entry"


@pytest.mark.parametrize("platform, completes", [("cron", True), ("cli", False)])
def test_a_cron_run_waits_out_a_throttle_on_every_route_instead_of_failing(platform, completes):
    """Every route answers 429 for a while: an unattended run parks on the bounded recovery
    ladder, re-walks the chain, and completes once a route reopens. An attended session still
    ends the turn (the user is there to decide)."""
    agent = _agent([LAST], platform=platform)
    throttled = {"left": 4}

    def fake_call(_kwargs):
        if agent.model == PRIMARY[1]:
            raise _Allowance429()
        if throttled["left"] > 0:
            throttled["left"] -= 1
            raise _Allowance429()
        return _reply("done after the throttle")

    result = _run(agent, fake_call)

    assert (result.get("completed") is True) is completes
    if completes:
        assert result["final_response"] == "done after the throttle"
        assert agent.model == LAST["model"]
    else:
        assert result.get("failure_reason") == "rate_limit"
        assert throttled["left"] > 0, "the attended turn stopped without waiting the throttle out"


class _UsageWindow402(Exception):
    status_code = 402

    def __init__(self):
        message = "Your included Hermes usage for today is used up and you have no top-up credits."
        super().__init__(message)
        self.response = SimpleNamespace(headers={})
        self.body = {"error": {"code": "usage_window_and_credits_exhausted", "message": message}}


@pytest.mark.parametrize("platform, completes", [("cron", True), ("cli", False)])
def test_a_plan_limit_402_on_the_main_model_moves_a_cron_run_down_the_chain(platform, completes):
    """The Nous usage-window 402 declines automatic fallback so an attended user can choose from
    the limit card. A cron run has no card: it takes the configured chain."""
    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()),
        patch("agent.context_compressor.get_model_context_length", return_value=200_000),
    ):
        agent = AIAgent(
            api_key="nous-key-abcdef12", base_url="https://inference-api.nousresearch.com/v1",
            provider="nous", model="vendor/nous-sim", quiet_mode=True, skip_context_files=True,
            skip_memory=True, fallback_model=[LAST], platform=platform,
        )
    agent.client = MagicMock()
    agent._api_max_retries = 1

    def fake_call(_kwargs):
        if agent.provider == "nous":
            raise _UsageWindow402()
        return _reply("ran on the local model")

    result = _run(agent, fake_call)

    assert (result.get("completed") is True) is completes
    if completes:
        assert result["final_response"] == "ran on the local model"
    else:
        assert agent.provider == "nous" and result.get("failure_reason") == "billing"
