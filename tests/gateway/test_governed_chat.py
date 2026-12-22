"""Normal gateway chat over a real loopback provider. All inputs are fabricated."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
from threading import get_ident
from time import monotonic
from types import SimpleNamespace

import pytest

from tests.gateway.fixtures.local_recovery_probe import child_env
from tests.gateway.test_session_llm_oneshot import _gateway


@pytest.mark.asyncio
@pytest.mark.parametrize('copy_context', [True, False])
async def test_gateway_worker_enforces_governance_inside_executor(monkeypatch, copy_context):
    from agent.governed_turn import (
        WITHHELD_REPLY, GovernedTurn, current_governed_turn, governed_turn_scope,
    )
    from agent.turn_finalizer import apply_llm_output_transform
    from gateway.run import GatewayRunner
    from gateway.session_runtime_workers import start_turn_worker
    from tools.registry import registry

    seen = []
    loop_thread = get_ident()

    def lookup(_args, **kwargs):
        seen.append(('tool', current_governed_turn()))
        return '{"value":"synthetic"}'

    def validate(_text):
        seen.append(('validator', current_governed_turn()))
        return False

    def execute():
        assert get_ident() != loop_thread
        assert current_governed_turn() is policy
        assert 'not authorized' in registry.dispatch('fixture_unlisted', {})
        assert not seen
        assert 'synthetic' in registry.dispatch('fixture_lookup', {})
        return apply_llm_output_transform(
            SimpleNamespace(session_id='fixture', model='fixture'), 'raw candidate', turn_id='fixture',
        )[0]

    monkeypatch.setattr('gateway.session_authorities.active_authority', lambda _runner: None)
    registry.register(name='fixture_lookup', toolset='fixture', schema={}, handler=lookup)
    registry.register(name='fixture_unlisted', toolset='fixture', schema={}, handler=lookup)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            runner = SimpleNamespace(_get_executor=lambda: pool)

            async def submit(call):
                if copy_context:
                    return await GatewayRunner._run_in_executor_with_context(runner, call)
                return await asyncio.get_running_loop().run_in_executor(pool, call)

            runner._run_in_executor_with_context = submit
            policy = GovernedTurn(validate=validate, deadline=monotonic() + 20,
                                  allowed_tools={'fixture_lookup'})
            worker = GatewayRunner._RunAgentWorker()
            with governed_turn_scope(policy):
                start_turn_worker(runner, worker, [], execute)
            assert await worker.executor_task == WITHHELD_REPLY
            assert len(seen) == 2 and all(bound is policy for _, bound in seen)
            worker = GatewayRunner._RunAgentWorker()
            start_turn_worker(runner, worker, [], current_governed_turn)
            assert await worker.executor_task is None
    finally:
        registry.deregister('fixture_lookup')
        registry.deregister('fixture_unlisted')


PLUGIN = """\
from agent.governed_turn import GovernedTurn


def select(text, received_at, source):
    if text not in {'REJECT', 'PASS', 'EXPIRE'}:
        return None
    assert source['platform'] == 'local'
    return GovernedTurn.from_arrival(
        received_at=None if received_at is None else received_at - (60 if text == 'EXPIRE' else 0),
        timeout=30, validate=lambda reply: reply == 'RECOVERY_ACK_PASS')


def register(ctx):
    ctx.register_hook('govern_gateway_turn', select)
"""


def test_finite_chat_obeys_selected_policy_without_affecting_other_turns(tmp_path):
    root = Path(__file__).resolve().parents[2]
    with _gateway(tmp_path, plugin_code=PLUGIN) as (home, work, peer, _):
        env = child_env()
        env.update(HOME=str(tmp_path / 'user'), USERPROFILE=str(tmp_path / 'user'),
                   HERMES_HOME=str(home), PYTHONPATH=str(root), PYTHONUNBUFFERED='1')

        def chat(text):
            proc = subprocess.run([sys.executable, '-m', 'hermes_cli.main', 'chat', '--oneshot',
                                   '--format', 'stream-json', '-q', text], cwd=work, env=env,
                                  capture_output=True, text=True, timeout=60)
            frames = [json.loads(line) for line in proc.stdout.splitlines() if line.startswith('{')]
            assert frames, (proc.returncode, proc.stdout, proc.stderr)
            return proc

        rejected = chat('REJECT')
        assert rejected.returncode != 0, rejected
        assert 'RECOVERY_ACK_REJECT' not in rejected.stdout + rejected.stderr, rejected
        passed = chat('PASS')
        assert passed.returncode == 0 and 'RECOVERY_ACK_PASS' in passed.stdout, passed
        expired = chat('EXPIRE')
        assert expired.returncode != 0 and not any(
            msg['content'] == 'EXPIRE' for req in peer.requests for msg in req['messages']), expired
        ordinary = chat('ORDINARY')
        assert ordinary.returncode == 0 and 'RECOVERY_ACK_ORDINARY' in ordinary.stdout, ordinary
