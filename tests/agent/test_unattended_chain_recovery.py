"""Unattended (cron) runs take the configured chain where an attended turn would stop.

Two recovery gates were written for a person at the keyboard: the Nous usage-window 402 declines
automatic fallback (the limit card offers another model), and the post-exhaustion recovery
ladder skips rate limits (the user decides whether to wait). A cron run has nobody to ask, so it
advances the configured chain on the first and waits out the second, then re-walks the chain.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.error_classifier import ClassifiedError, FailoverReason
from agent.turn_api_error import _configured_quota_backup
from agent.turn_recovery_autorecover import auto_recover_after_exhaustion, ladder_eligible


def _agent(platform, *, pending=True):
    return SimpleNamespace(
        platform=platform, _fallback_chain=[{"provider": "spark", "model": "GLM-5.3-Flash"}], _fallback_index=1,
        _auto_recovery_cycles=5, _current_streamed_assistant_text="", log_prefix="",
        _has_pending_fallback=lambda: pending, _has_content_after_think_block=lambda text: bool(text),
        _emit_diagnostic_status=lambda *a, **k: None, _emit_diagnostic_wait=lambda *a, **k: None,
        _client_log_context=lambda: "",
    )


def _usage_window_402():
    return ClassifiedError(reason=FailoverReason.billing, status_code=402, provider="nous", retryable=False,
                           should_fallback=False, error_context={"usage_window": True})


@pytest.mark.parametrize("platform, advances", [("cron", True), ("cli", False), ("telegram", False)])
def test_usage_window_402_advances_the_chain_only_when_unattended(platform, advances):
    assert _configured_quota_backup(_agent(platform), _usage_window_402()) is advances


def test_usage_window_402_needs_a_chain_entry_left():
    assert _configured_quota_backup(_agent("cron", pending=False), _usage_window_402()) is False


@pytest.mark.parametrize("platform, reason, eligible", [
    ("cron", FailoverReason.rate_limit, True),
    ("cron", FailoverReason.upstream_rate_limit, True),
    ("cron", FailoverReason.billing, False),  # credits do not come back in minutes
    ("cli", FailoverReason.rate_limit, False),
    ("cli", FailoverReason.overloaded, True),
])
def test_recovery_ladder_takes_rate_limits_only_on_cron(platform, reason, eligible):
    classified = ClassifiedError(reason=reason, status_code=429)
    assert ladder_eligible(_agent(platform), classified) is eligible


@pytest.mark.parametrize("platform, rewound", [("cron", 0), ("cli", 1)])
def test_a_cron_ladder_cycle_reopens_the_fallback_chain(platform, rewound):
    agent = _agent(platform)
    retry = SimpleNamespace(auto_recovery_cycles_used=0, restart_with_redirected_messages=False, offline_waited_s=0.0)
    classified = ClassifiedError(reason=FailoverReason.overloaded, status_code=503)
    with patch("agent.turn_interrupt_exit.interruptible_backoff_sleep", return_value=None):
        verdict = auto_recover_after_exhaustion(
            agent, RuntimeError("503"), classified, retry, messages=[], conversation_history=None,
            api_call_count=3)
    assert verdict == {"action": "continue"}
    assert agent._fallback_index == rewound
