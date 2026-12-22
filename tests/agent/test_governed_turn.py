from threading import Event
from time import monotonic
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent.governed_turn import (
    GovernedTurn, TIMEOUT_REPLY, UNSUPPORTED_REPLY, WITHHELD_REPLY,
    current_governed_turn, governed_turn_scope, unexpired_reply,
)


@pytest.mark.parametrize('verdict', [False, None, 1, 'yes'])
def test_only_true_authorizes_the_exact_reply(verdict):
    policy = GovernedTurn(validate=lambda text: verdict, deadline=monotonic() + 5)
    assert policy.check_reply('candidate') == WITHHELD_REPLY


def test_approved_reply_is_not_deliverable_after_deadline(monkeypatch):
    import agent.governed_turn as governance

    policy = GovernedTurn(validate=lambda text: True, deadline=monotonic() + 5)
    approved = policy.check_reply('candidate')
    assert approved == 'candidate'
    assert unexpired_reply(approved) is approved
    monkeypatch.setattr(governance.time, 'monotonic', lambda: policy.deadline)
    assert unexpired_reply(approved) == TIMEOUT_REPLY


@pytest.mark.parametrize('entry', ['registry', 'generic'])
def test_only_declared_lookup_runs_and_late_result_is_discarded(entry):
    from tools.calls import handle_function_call
    from tools.registry import registry

    invoked, release, finished = Event(), Event(), Event()
    policies = []

    def lookup(_args, **kwargs):
        policies.append(current_governed_turn())
        invoked.set()
        if policies[-1] is not None:
            release.wait(5)
        finished.set()
        return '{"value":"synthetic result"}'

    name = 'synthetic_lookup'
    registry.register(name=name, toolset='synthetic', schema={}, handler=lookup)
    dispatch = registry.dispatch if entry == 'registry' else handle_function_call
    try:
        # Warm generic tool discovery outside the timed test. No governed budget
        # should be consumed by cold fixture imports on a loaded test runner.
        assert 'synthetic result' in dispatch(name, {})
        invoked.clear()
        finished.clear()
        policies.clear()
        with governed_turn_scope(GovernedTurn(validate=lambda text: True, deadline=monotonic() + 5)):
            assert 'not authorized' in dispatch(name, {})
            assert not invoked.is_set()
        policy = GovernedTurn(validate=lambda text: True, deadline=monotonic() + 2,
                              allowed_tools={name})
        with governed_turn_scope(policy):
            result = dispatch(name, {})
        assert invoked.is_set() and policies == [policy]
        assert 'deadline expired' in result
        assert not finished.is_set()
        release.set()
        assert finished.wait(5)
        assert 'synthetic result' in dispatch(name, {})
        assert policies == [policy, None]
    finally:
        release.set()
        registry.deregister(name)


def test_external_agent_transport_fails_closed_without_model_substitution(monkeypatch):
    from agent import conversation_loop

    invoke = Mock()
    monkeypatch.setattr(conversation_loop, '_codex_app_server_turn', invoke)
    agent = SimpleNamespace(api_mode='codex_app_server')
    policy = GovernedTurn(validate=lambda text: True, deadline=monotonic() + 5)
    with governed_turn_scope(policy):
        result = conversation_loop._turn_without_loop(agent, SimpleNamespace(messages=[]), '')
    assert result['failed'] and result['final_response'] == UNSUPPORTED_REPLY
    invoke.assert_not_called()


def test_concurrent_tool_refusal_precedes_request_middleware(monkeypatch):
    from agent.agent_runtime_helpers import invoke_tool
    from hermes_cli import middleware

    request = Mock(return_value=SimpleNamespace(payload={}, trace=[]))
    monkeypatch.setattr(middleware, 'apply_tool_request_middleware', request)
    with governed_turn_scope(GovernedTurn(validate=lambda _: True, deadline=monotonic() + 5)):
        agent = SimpleNamespace(session_id='', valid_tool_names=[])
        assert 'not authorized' in invoke_tool(agent, 'synthetic_forbidden', {}, '')
    request.assert_not_called()


@pytest.mark.parametrize('route', ['inline', 'concurrent'])
def test_direct_agent_dispatch_observes_policy_and_discards_late_result(route, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from agent.agent_runtime_helpers import invoke_tool
    from agent import inline_tool_executors as inline
    from tools.context import propagate_context_to_thread

    release = Event()
    observed = []
    name = 'synthetic_lookup'

    def lookup(*_args):
        observed.append(current_governed_turn())
        release.wait(2)
        return 'late lookup'

    if route == 'inline':
        execute = lambda: inline._coerced(name, lookup)(None, {}, inline.InlineToolContext('', '', None))
    else:
        monkeypatch.setattr(inline, 'resolve_invoke_tool_executor', lambda *_: lookup)
        monkeypatch.setattr(inline, 'emit_terminal_post_tool_call', lambda *_, **__: None)
        monkeypatch.setattr(inline, 'apply_transform_tool_result', lambda *_, **kw: kw['result'])
        agent = SimpleNamespace(session_id='', valid_tool_names=[])
        execute = lambda: invoke_tool(agent, name, {}, '', pre_tool_block_checked=True,
                                      skip_tool_request_middleware=True, skip_tool_execution_middleware=True)

    policy = GovernedTurn(validate=lambda _: True, deadline=monotonic() + 0.5, allowed_tools=frozenset({name}))
    try:
        with ThreadPoolExecutor(max_workers=1) as pool, governed_turn_scope(policy):
            assert 'deadline expired' in pool.submit(propagate_context_to_thread(execute)).result(5)
            assert observed == [policy]
            assert pool.submit(current_governed_turn).result(5) is None
    finally:
        release.set()


def test_catalog_bridge_discards_late_result(monkeypatch):
    from tools import calls, deferral

    entered, release = Event(), Event()

    def catalog(*args, **kwargs):
        entered.set()
        release.wait(3)
        return 'late catalog'

    monkeypatch.setattr(calls.schemas, 'get_tool_definitions', lambda **_: [])
    monkeypatch.setattr(deferral, 'dispatch_tool_search', catalog)
    name = deferral.TOOL_SEARCH_NAME
    try:
        with governed_turn_scope(GovernedTurn(validate=lambda _: True, deadline=monotonic() + 0.5,
                                               allowed_tools=frozenset({name}))):
            result = calls.handle_function_call(name, {})
        assert entered.is_set()
        assert 'deadline expired' in result
    finally:
        release.set()