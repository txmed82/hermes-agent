"""The gateway's own model surfaces while an update waits for the restart (``hermes_cli/model_skew.py``):
the last list is served, a listed model can be picked, anything that needs the new code is refused."""

import asyncio
from types import SimpleNamespace

import pytest

from gateway import code_skew
from gateway.slash_commands_model import GatewayModelCommandsMixin, _ModelSwitchContext
from hermes_cli import model_skew
from hermes_cli.inventory import ConfigContext
from hermes_cli.model_switch import ModelSwitchResult
from persistence.core.errors import AuthorityRefusal

ROWS = [{"slug": "anthropic", "name": "Anthropic", "models": ["claude-a", "claude-b"]}]


@pytest.fixture(autouse=True)
def updated_on_disk(monkeypatch):
    """This process listed two models before the checkout moved, and must not build another list."""
    model_skew.load_switch_modules()
    monkeypatch.setattr(model_skew, "_payloads", {})
    model_skew._remember((False, False), {"providers": ROWS, "model": "claude-a", "provider": "anthropic"})
    monkeypatch.setattr(code_skew, "detect_code_skew", lambda: ("abc1234567", "def4567890"))
    monkeypatch.setattr("hermes_cli.inventory.build_model_options_payload",
                        lambda *_a, **_k: pytest.fail("built a list on stale code"))
    monkeypatch.setattr("hermes_cli.inventory.load_picker_context",
                        lambda: ConfigContext("anthropic", "claude-a", "", {}, []))
    monkeypatch.setattr("hermes_cli.model_switch.switch_model", lambda **kw: ModelSwitchResult(
        success=True, target_provider="anthropic", new_model=kw["raw_input"]))


@pytest.mark.parametrize(("model", "allowed"), [("claude-b", True), ("claude-next", False)])
def test_chat_model_command(monkeypatch, model, allowed):
    monkeypatch.setattr("hermes_cli.context_switch_guard.enrich_model_switch_warnings_for_gateway",
                        lambda *_a, **_k: None)
    ctx = _ModelSwitchContext(session_key="s", source=None, config_path=None, persist_global=False)
    result, error = asyncio.run(
        GatewayModelCommandsMixin()._perform_model_switch(ctx, model, "anthropic", None))
    if allowed:
        assert error is None and result.new_model == model
    else:
        assert result is None and "def4567890" in error and "restart" in error


def _options():
    from gateway.session_config import model_options
    from hermes_constants import get_hermes_home

    home = str(get_hermes_home())
    connection = SimpleNamespace(authority=SimpleNamespace(profile_id=home),
                                 actor=SimpleNamespace(profile_id=home, capabilities=["session:read"]))
    return asyncio.run(model_options(connection, SimpleNamespace(session_id=None), {}))


def test_local_session_picker_gets_the_last_list():
    result = _options()
    assert result["restart_pending"] is True
    assert result["providers"][0]["models"] == ["claude-a", "claude-b"]


def test_local_session_picker_with_no_list_says_a_restart_is_required(monkeypatch):
    monkeypatch.setattr(model_skew, "_payloads", {})
    with pytest.raises(AuthorityRefusal) as refused:
        _options()
    assert refused.value.reason == "restart_required"
    assert "def4567890" in refused.value.detail


@pytest.mark.parametrize("listed", [True, False])
def test_api_server_route(monkeypatch, listed):
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    from gateway.config import PlatformConfig
    from gateway.platforms.api_server import APIServerAdapter

    if not listed:
        monkeypatch.setattr(model_skew, "_payloads", {})

    async def get():
        app = web.Application()
        app.router.add_get("/api/model/options",
                           APIServerAdapter(PlatformConfig(enabled=True))._handle_model_options)
        async with TestClient(TestServer(app)) as client:
            response = await client.get("/api/model/options")
            return response.status, await response.json()
    status, body = asyncio.run(get())
    if listed:
        assert (status, body["restart_pending"], len(body["providers"])) == (200, True, 1)
    else:
        assert status == 503 and "Restart required" in str(body)


@pytest.mark.parametrize("multiplex", [True, False])
def test_boot_warms_every_served_profile_and_the_launch_home_once(monkeypatch, tmp_path, multiplex):
    from contextlib import contextmanager
    from pathlib import Path

    from gateway import run_bootstrap
    from hermes_cli.config import get_process_hermes_home
    from hermes_constants import get_hermes_home

    launch, served = Path(get_process_hermes_home()), tmp_path / "served"
    seen, opened = [], []

    @contextmanager
    def scope(home):
        opened.append(Path(home))
        yield
    monkeypatch.setattr("gateway.run._profile_runtime_scope", scope)
    monkeypatch.setattr("gateway.run._multiplex_profile_homes", lambda _config: [("a", served), ("b", served)])
    monkeypatch.setattr(model_skew, "start_warm_up", lambda scopes: seen.extend(scopes()))
    run_bootstrap._start_gateway_warm_model_lists(
        SimpleNamespace(config=SimpleNamespace(multiplex_profiles=multiplex)))
    for enter in seen:
        with enter():
            assert get_hermes_home()
    assert len(seen) == (2 if multiplex else 1)
    assert opened == ([served, launch] if multiplex else [])


def test_local_session_pick_of_an_unlisted_model_is_refused_before_anything_is_written(monkeypatch):
    from gateway import session_mutation_model

    policy = SimpleNamespace(follows_profile=True)
    monkeypatch.setattr("gateway.session_policy.restore_policy", lambda _policy: policy)
    monkeypatch.setattr(session_mutation_model, "_current_route", lambda *_a: (
        {}, session_mutation_model._Route("anthropic", "claude-a", "", "")))
    monkeypatch.setattr(session_mutation_model, "_alias_credential",
                        lambda *_a: pytest.fail("went on after the refusal"))
    prepared = {"snapshot": {"receipt": {"policy": {}}}}
    with pytest.raises(AuthorityRefusal) as refused:
        asyncio.run(session_mutation_model.prepare_model(
            None, None, {"model": "claude-next", "provider": "anthropic"}, prepared))
    assert refused.value.reason == "model_resolution_failed"
    assert "claude-next is not in the current model list" in refused.value.detail
