"""Cron jobs never pin a model, and a run that exhausts every provider is re-queued once.

Colin (2026-12-21): "no job should ever be paired to a specific model... it should use the
default model so it just follows the process of falling back and running if credits are out."
Contract: every write path refuses a per-job model/provider/endpoint (or ``pinned=True``) unless
the operator passes ``allow_model_pin``; a cron run that still fails after walking its whole
fallback chain on credits/quota is re-queued once, 30 minutes later, and the owner's notice
names every provider tried.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

import cron.scheduler as sched
from cron import unreachable_retry as ur
from cron.jobs import create_job, get_job, list_jobs, mark_job_run, update_job
from cron.jobs_model_pin import MODEL_PIN_REFUSED


@pytest.fixture
def tmp_cron_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


# --- 1. jobs never pin models ----------------------------------------------------------------

@pytest.mark.parametrize("pin", [
    {"model": "vendor/model"}, {"provider": "nous"}, {"base_url": "https://relay.invalid/v1"},
    {"pinned": True},
])
def test_create_refuses_every_kind_of_pin(tmp_cron_home, pin):
    with pytest.raises(ValueError) as exc:
        create_job("weekly newsletter", "0 7 * * 1", **pin)
    assert str(exc.value) == MODEL_PIN_REFUSED
    assert list_jobs(include_disabled=True) == []


def test_operator_override_still_pins(tmp_cron_home):
    job = create_job("weekly newsletter", "0 7 * * 1", model="vendor/model", provider="nous",
                     allow_model_pin=True)
    assert (job["model"], job["provider"]) == ("vendor/model", "nous")


def test_update_refuses_a_new_pin_but_always_allows_clearing(tmp_cron_home):
    job = create_job("weekly newsletter", "0 7 * * 1")
    with pytest.raises(ValueError, match="--allow-model-pin"):
        update_job(job["id"], {"model": "vendor/model"})
    with pytest.raises(ValueError, match="--allow-model-pin"):
        update_job(job["id"], {"pinned": True})
    assert not get_job(job["id"]).get("model")

    legacy = create_job("legacy", "0 7 * * 1", model="vendor/model", provider="nous", allow_model_pin=True)
    # Re-sending the stored pin with an unrelated edit is not a new pin; neither is pinned=True on
    # a job that already carries a model (a no-op).
    assert update_job(legacy["id"], {"name": "renamed", "model": "vendor/model"})["name"] == "renamed"
    assert update_job(legacy["id"], {"name": "again", "pinned": True})["model"] == "vendor/model"
    cleared = update_job(legacy["id"], {"pinned": False})
    assert not cleared.get("model") and not cleared.get("provider")


# --- 3. last-resort guarantee: one 30-minute re-queue ---------------------------------------

def test_providers_exhausted_requeues_once_30_minutes_later(tmp_cron_home, monkeypatch):
    now = datetime(2099, 12, 21, 13, 16, tzinfo=UTC)  # a Monday
    monkeypatch.setattr("cron.jobs._hermes_now", lambda: now)
    monkeypatch.setattr(ur, "_hermes_now", lambda: now)
    weekly = create_job("TNG Monday newsletter", "0 13 * * 1")

    assert mark_job_run(weekly["id"], False, "RuntimeError: HTTP 402: out of credits", providers_exhausted=True)
    parked = get_job(weekly["id"])
    assert datetime.fromisoformat(parked["next_run_at"]) == now + timedelta(minutes=30)
    assert parked[ur.STATE_KEY]["cause"] == ur.PROVIDERS_EXHAUSTED_CAUSE

    # The re-run fails the same way: no second re-queue, the job waits for next Monday.
    assert mark_job_run(weekly["id"], False, "RuntimeError: HTTP 402: out of credits", providers_exhausted=True)
    natural = get_job(weekly["id"])
    assert natural.get(ur.STATE_KEY) is None
    assert datetime.fromisoformat(natural["next_run_at"]) - now > timedelta(days=6)


@pytest.mark.parametrize("result, error, expected", [
    ({"failure_reason": "billing"}, "HTTP 402: out of credits", ur.PROVIDERS_EXHAUSTED_CAUSE),
    ({"failure_reason": "rate_limit"}, "HTTP 429", ur.PROVIDERS_EXHAUSTED_CAUSE),
    (None, "RuntimeError: HTTP 402: You have run out of credits", ur.PROVIDERS_EXHAUSTED_CAUSE),
    ({"failure_reason": "content_policy_blocked"}, "refused", None),
    ({"failure_reason": "context_overflow"}, "too long", None),
])
def test_only_provider_exhaustion_is_flagged(result, error, expected):
    job = {"id": "j", "schedule": {"kind": "cron", "expr": "0 7 * * 1"}}
    agent = SimpleNamespace(session_api_calls=35)
    assert ur.flag_transient_retry_failure(job, RuntimeError(error), agent, result) == expected
    assert bool(job.get("_providers_exhausted")) is (expected is not None)


@pytest.mark.parametrize("reason", ["content_policy_blocked", "context_overflow"])
def test_the_agents_own_reason_outranks_text_and_resolution_stamps(reason):
    """A classified non-exhaustion verdict is final, whatever the exception text or a wrapped
    pre-agent resolution error says."""
    resolve = RuntimeError("No usable credentials")
    resolve.route_attempts = [{"provider": "spark", "model": "GLM-5.3-Flash", "outcome": "could not start"}]
    wrapped = RuntimeError("HTTP 429 rate limit; timed out")
    wrapped.__cause__ = resolve
    job = {"id": "s", "script": "collect.py"}
    agent = SimpleNamespace(session_api_calls=4)
    assert ur.flag_transient_retry_failure(job, wrapped, agent, {"failure_reason": reason}) is None
    assert "_providers_exhausted" not in job


def test_a_context_scripts_own_429_text_is_not_provider_exhaustion():
    """Unclassified failure of a script job that never reached the model: its "HTTP 429" may be
    the script's, so it is not re-queued."""
    job = {"id": "s", "script": "collect.py"}
    agent = SimpleNamespace(session_api_calls=0)
    assert ur.flag_transient_retry_failure(job, RuntimeError("Script failed: HTTP 429"), agent, None) is None
    reached = {"id": "r", "script": "collect.py"}
    assert ur.flag_transient_retry_failure(
        reached, RuntimeError("HTTP 429: rate limit exceeded"), SimpleNamespace(session_api_calls=2), None,
    ) == ur.PROVIDERS_EXHAUSTED_CAUSE


def test_a_context_script_job_is_still_requeued_but_a_monitor_job_is_not():
    agent = SimpleNamespace(session_api_calls=3)
    scripted = {"id": "s", "script": "collect.py"}
    assert ur.flag_transient_retry_failure(scripted, RuntimeError("x"), agent, {"failure_reason": "billing"}) \
        == ur.PROVIDERS_EXHAUSTED_CAUSE
    monitored = {"id": "m", "monitor_url": "https://example.invalid"}
    assert ur.flag_transient_retry_failure(monitored, RuntimeError("x"), agent, {"failure_reason": "billing"}) is None
    # A script-only job never reaches a model: its own "HTTP 429" text is not provider exhaustion.
    script_only = {"id": "n", "script": "ping.sh", "no_agent": True}
    assert ur.flag_transient_retry_failure(script_only, RuntimeError("Script failed: HTTP 429"), None, None) is None


def test_notice_names_every_provider_tried_and_the_requeue_time(tmp_cron_home, monkeypatch):
    now = datetime(2099, 12, 21, 13, 16, tzinfo=UTC)
    monkeypatch.setattr("cron.jobs._hermes_now", lambda: now)
    monkeypatch.setattr(ur, "_hermes_now", lambda: now)
    job = create_job("TNG Monday newsletter", "0 13 * * 1")
    from agent.route_attempts import record_route_attempt
    agent = SimpleNamespace(provider="spark", model="GLM-5.3-Flash", session_api_calls=35)
    record_route_attempt(agent, "google-ai-ultra", "gemini-4-neon", "sign-in or allowance unavailable")
    record_route_attempt(agent, "xai-oauth", "grok-4.7", "billing")
    error = RuntimeError("HTTP 429: rate limit exceeded")
    result = {"failure_reason": "rate_limit"}

    ur.flag_transient_retry_failure(job, error, agent, result)
    sched._record_providers_tried(job, error, agent, result)
    text, *_ = sched._compose_run_delivery(
        job, success=False, error=str(error), final_response="", output_file=None)

    assert ("Providers tried: google-ai-ultra/gemini-4-neon (sign-in or allowance unavailable), "
            "xai-oauth/grok-4.7 (out of credits), spark/GLM-5.3-Flash (rate limited).") in text
    assert "Hermes will run this job again once at 13:46" in text


def test_routes_skipped_before_the_agent_existed_reach_the_notice(tmp_cron_home):
    """Pre-agent resolution found no usable route at all: the exception carries the routes."""
    job = create_job("TNG Monday newsletter", "0 13 * * 1")
    err = RuntimeError("No usable credentials for provider 'google-ai-ultra'")
    err.route_attempts = [
        {"provider": "google-ai-ultra", "model": "gemini-4-neon", "outcome": "sign-in or allowance unavailable"},
        {"provider": "spark", "model": "GLM-5.3-Flash", "outcome": "could not start"},
    ]
    wrapped = RuntimeError("AuthError: No usable credentials")
    wrapped.__cause__ = err
    sched._record_providers_tried(job, wrapped, None, None)
    assert job["_providers_tried"] == (
        "google-ai-ultra/gemini-4-neon (sign-in or allowance unavailable), spark/GLM-5.3-Flash (could not start)")


def test_requeue_flags_cross_the_session_authority_boundary():
    from gateway.session_cron import RUN_JOB_FLAGS

    assert {"_providers_exhausted", "_providers_tried"} <= set(RUN_JOB_FLAGS)
