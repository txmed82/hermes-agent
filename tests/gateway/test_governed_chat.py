"""Normal gateway chat over a real loopback provider. All inputs are fabricated."""
import json
from pathlib import Path
import subprocess
import sys

from tests.gateway.fixtures.local_recovery_probe import child_env
from tests.gateway.test_session_llm_oneshot import _gateway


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
