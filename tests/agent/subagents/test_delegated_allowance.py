"""Account allowance stops on the default delegation route (no live provider plugins)."""
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.subagents.child_run import _SchemaOutcome, _build_result_entry
from agent.subagents.resumable import classify
from agent.subagents.routes import resolve_task_routes
from agent.subagents.spawn import _build_children
from providers import get_provider_profile
from providers.base import ProviderProfile
from run_agent import AIAgent


class GeminiAPIError(Exception):
    status_code = 429
    code = "google_allowance_limit"
    response = SimpleNamespace(headers={"retry-after": "30"})


BACKUP = {"provider": "deepseek", "model": "deepseek-flash"}
ULTRA = "google-ai-ultra"


def _run(chain, *, reset=None, request=None, effects=None, unavailable=False, reason="rate_limit", pool=None):
    cfg = {"provider": ULTRA, "model": "primary", "fallback_providers": chain}
    runtime = {"provider": ULTRA, "base_url": "https://primary.example/v1", "api_key": "test",
               "api_mode": "chat_completions"}
    tasks = [{"goal": "reply once"}]
    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
        patch("hermes_cli.runtime_provider.resolve_runtime_provider", return_value=runtime),
        patch("agent.subagents.config._load_config", return_value=cfg),
    ):
        parent = AIAgent(api_key="test", provider="custom", model="parent", base_url="https://parent.example/v1",
                         quiet_mode=True, skip_context_files=True, skip_memory=True,
                         fallback_model={"provider": "openrouter", "model": "other"})
        routes, error = resolve_task_routes(tasks, cfg, parent)
        assert not error and not routes[0].error
        if request:
            routes[0].request = request
        children, error = _build_children(tasks, [None], routes, top_role="leaf", max_iterations=5,
                                          parent_agent=parent, live_deleg_id=None, live_writers=[])
        assert not error
        child = children[0][2]
    assert child.provider == child.requested_provider == ULTRA
    if effects is not None:
        child.tools = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}]
        child.valid_tool_names = {"read_file"}
    calls = []
    context = {"google_error_kind": "allowance_limit", "pool": pool or "google-ai-ultra-monthly"}
    if reset:
        context["reset_after_s"] = reset
    verdict = {"reason": reason, "retryable": False, "should_rotate_credential": False,
               "should_fallback": False, "error_context": context}

    def send(kwargs):
        calls.append((child.provider, child.model))
        if effects is not None and len(calls) == 1:
            tool = SimpleNamespace(id="call_one", type="function",
                                   function=SimpleNamespace(name="read_file", arguments='{"path":"test"}'))
            msg = SimpleNamespace(content=None, tool_calls=[tool])
            return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="tool_calls")], usage=None)
        if child.provider == ULTRA:
            raise GeminiAPIError("allowance exhausted")
        msg = SimpleNamespace(content="done", tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")], usage=None)

    def execute(message, messages, *_):
        effects.append(message.tool_calls[0].id)
        messages.append({"role": "tool", "tool_call_id": effects[-1], "content": "read once"})

    profile = ProviderProfile(name=ULTRA, classify_api_error=lambda *a, **kw: verdict)
    client = MagicMock(base_url="https://backup.example/v1", api_key="test")
    with (
        patch.object(child, "_interruptible_api_call", side_effect=send),
        patch.object(child, "_execute_tool_calls", side_effect=execute),
        patch("providers.get_provider_profile", side_effect=lambda p: profile if p == ULTRA else get_provider_profile(p)),
        patch("agent.auxiliary_client.resolve_provider_client",
              return_value=(None, None) if unavailable else (client, BACKUP["model"])) as resolve,
    ):
        result = child.run_conversation("reply once")
    entry = _build_result_entry(child, result, 0, 0, _SchemaOutcome(None, None, [], 0))
    child.close()
    parent.close()
    return calls, resolve.call_count, entry


def test_default_child_uses_own_declared_backup_once():
    calls, resolved, entry = _run([BACKUP])
    assert calls == [(ULTRA, "primary"), ("deepseek", "deepseek-flash")]
    assert resolved == 1 and entry["status"] == "completed" and entry["summary"] == "done"


def test_hard_stop_without_reset_is_not_scheduled():
    calls, resolved, entry = _run([])
    assert calls == [(ULTRA, "primary")] and not resolved
    assert entry["failure_reason"] == "rate_limit"
    assert "failure_resets_at" not in entry
    assert classify(entry, None) == ("resumable", "ON_FIX", None)


def test_only_attested_reset_schedules_the_hard_stop():
    before = time.time()
    _, _, entry = _run([], reset=1200)
    state, mode, at = classify(entry, None)
    assert (state, mode) == ("resumable", "AUTO_AT")
    assert before + 1200 <= at <= time.time() + 1200


def test_completed_tool_round_is_not_replayed():
    effects = []
    calls, resolved, entry = _run([BACKUP], effects=effects)
    assert effects == ["call_one"]
    assert calls == [(ULTRA, "primary"), (ULTRA, "primary"), ("deepseek", "deepseek-flash")]
    assert resolved == 1 and entry["status"] == "completed"


def test_unavailable_backup_does_not_borrow_from_parent():
    calls, resolved, entry = _run([BACKUP], unavailable=True)
    assert calls == [(ULTRA, "primary")] and resolved == 1
    assert classify(entry, None) == ("resumable", "ON_FIX", None)


def test_task_pin_still_uses_the_routes_declared_backup():
    # An operator-configured chain is explicit consent: a task pin does not turn the quota stop terminal.
    calls, resolved, entry = _run([BACKUP], request={"model": "primary"})
    assert calls == [(ULTRA, "primary"), ("deepseek", "deepseek-flash")]
    assert resolved == 1 and entry["status"] == "completed"


@pytest.mark.parametrize("reason,pool", [("rate_limit", "other"), ("billing", None)])
def test_other_profile_quota_stops_use_the_declared_backup(reason, pool):
    calls, resolved, entry = _run([BACKUP], reason=reason, pool=pool)
    assert calls == [(ULTRA, "primary"), ("deepseek", "deepseek-flash")] and resolved == 1
    assert not entry.get("monthly_allowance_exhausted")


@pytest.mark.parametrize("reason,pool", [("auth", None), ("content_policy_blocked", None)])
def test_auth_and_policy_stops_never_switch(reason, pool):
    calls, resolved, entry = _run([BACKUP], reason=reason, pool=pool)
    assert calls == [(ULTRA, "primary")] and not resolved
    assert not entry.get("monthly_allowance_exhausted")


def test_separate_veto_cannot_be_overridden_by_profile_details():
    from agent.error_classifier import FailoverReason

    veto = {"reason": FailoverReason.rate_limit, "retryable": False, "should_fallback": False,
            "error_context": {"google_error_kind": "allowance_limit", "pool": "google-ai-ultra-monthly"}}
    with patch("hermes_cli.plugins.get_plugin_error_classification", return_value=veto):
        calls, resolved, entry = _run([BACKUP])
    assert calls == [(ULTRA, "primary")] and not resolved
    assert not entry.get("monthly_allowance_exhausted")
