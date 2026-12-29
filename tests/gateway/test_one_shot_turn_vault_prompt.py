"""A turn submitted one-shot (``chat -q``: a restart resume, a cron relay, a teammate's message) in a chat
the Desktop has open still asks the Desktop for a login, an unlock or a one-time code.

The submission's ``finite`` flag said nobody could answer, so ``can_prompt_here`` refused before any card
was sent, and ``browser_vault save_login`` reported ``prompt_unavailable`` in 0.04 s with the Desktop
attached. The ``chat -q`` client is attached to the session as well and answers a vault request it has no
panel for with an error; that error is its own decline only, so the Desktop's card stays open, and with
no other viewer the prompt is unavailable at once, as before."""
import json
import threading
import time
from types import SimpleNamespace

import pytest

from gateway.config import Platform
from tests.waiting import wait_until


class _Peer:
    def __init__(self):
        self.frames = []

    def write(self, frame):
        self.frames.append(frame)
        return True

    def close(self):
        pass

    def request(self, method):
        return next((f for f in self.frames if f.get('method') == method and 'id' in f), None)


class _OneShotClient(_Peer):
    """The ``chat -q`` submitter: it has no vault panel and answers every vault request with an error,
    as ``hermes_cli.gateway_agent._answer_request`` does (``prompt not answered``)."""

    def write(self, frame):
        super().write(frame)
        if str(frame.get('method', '')).startswith('vault.') and 'id' in frame:
            from gateway.session_server_requests import resolve
            threading.Thread(target=resolve, args=({'jsonrpc': '2.0', 'id': frame['id'],
                                                    'error': {'code': -32000, 'message': 'prompt not answered'}},),
                             kwargs={'responder': lambda: self}, daemon=True).start()
        return True


def _session(*peers, session_id='s1'):
    from gateway.session_events import SessionEvents
    events = SessionEvents()
    for peer in peers:
        events.fanout.attach(peer)
    authority = SimpleNamespace(sessions={session_id: SimpleNamespace(event_stream=events)})
    return SimpleNamespace(_approval_owner=(authority, session_id, 1),
                           _ctx=SimpleNamespace(source=SimpleNamespace(platform=Platform.LOCAL)))


def _save_login():
    from unittest.mock import patch
    from tools import browser_vault_tool
    with patch.object(browser_vault_tool, '_focus_bound_origin', return_value=None), \
            patch.object(browser_vault_tool, '_current_page_origin', return_value='https://example.com'):
        return json.loads(browser_vault_tool.browser_vault_save_login(task_id='t'))


def _in_turn(turn, call, *, finite=True, unattended=False):
    """Run *call* inside the owner's vault scope on a turn the way the owner runs it: ``finite`` is the
    submission's ``chat -q`` flag (``unattended``: ``hermes -z``)."""
    from gateway.session_finite import finite_turn_scope
    from gateway.session_vault_prompt import vault_prompt_scope
    out = {}

    def run():
        with finite_turn_scope(finite, unattended), \
                vault_prompt_scope(turn, SimpleNamespace(_interrupt_requested=False)):
            out['result'] = call()
    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    return worker, out


def _answer(peer, method, value, responder=None):
    from gateway.session_server_requests import resolve
    wait_until(lambda: peer.request(method) is not None, what=f'{method} request')
    frame = {'jsonrpc': '2.0', 'id': peer.request(method)['id'], 'result': {'value': value}}
    assert resolve(frame, responder=responder)


def test_a_one_shot_turn_with_the_desktop_attached_opens_the_save_login_card():
    """The reported failure: a restart-resume turn (``chat -q``) in Bot Chat with the Desktop open. The
    card reaches the Desktop although the submitter declines it, and the Desktop's Cancel is a decline."""
    desktop, one_shot = _Peer(), _OneShotClient()
    worker, out = _in_turn(_session(one_shot, desktop), _save_login)
    _answer(desktop, 'vault.save_login', '', responder=lambda: desktop)
    worker.join(5)
    assert desktop.request('vault.save_login')['params'] == {
        'session_id': 's1', 'origin': 'https://example.com', 'site': 'example.com'}
    assert one_shot.request('vault.save_login') is not None  # it was asked too, and declined
    assert out['result']['error_type'] == 'save_declined'


def test_the_desktops_login_is_saved_after_the_one_shot_client_declined(monkeypatch):
    from tools import browser_vault_tool
    saved = {}

    class _Store:
        def add_item(self, kind, site, fields, origin):
            saved.update(fields, origin=origin)
            return SimpleNamespace(id='h1')
    monkeypatch.setattr(browser_vault_tool, 'get_vault_store', lambda: _Store(), raising=False)
    import agent.vault_store
    monkeypatch.setattr(agent.vault_store, 'get_vault_store', lambda: _Store())
    monkeypatch.setattr(browser_vault_tool, 'browser_vault_fill', lambda handle, task_id=None: json.dumps({'success': True}))
    desktop, one_shot = _Peer(), _OneShotClient()
    worker, out = _in_turn(_session(one_shot, desktop), _save_login)
    wait_until(lambda: one_shot.request('vault.save_login') is not None, what='one-shot request')
    time.sleep(0.3)  # the submitter's decline lands first and must not end the wait
    _answer(desktop, 'vault.save_login', json.dumps({'identifier': 'me@example.com', 'password': 'pw-7781'}),
            responder=lambda: desktop)
    worker.join(5)
    assert out['result']['success'] and out['result']['handle'] == 'h1'
    assert saved['password'] == 'pw-7781' and saved['origin'] == 'https://example.com'
    assert 'pw-7781' not in json.dumps(out['result'])
    assert not any('pw-7781' in repr(f) for f in desktop.frames + one_shot.frames)


@pytest.mark.parametrize('method, call', [
    ('vault.code', lambda unlock: unlock.get_code_prompt_callback()('example.com', '')),
    ('vault.unlock_prompt', lambda unlock: unlock.get_unlock_prompt_callback()('bitwarden', 'Bitwarden')),
])
def test_a_one_shot_turn_reaches_the_desktop_for_codes_and_unlocks(method, call):
    from agent.vault_backends import unlock
    desktop, one_shot = _Peer(), _OneShotClient()
    worker, out = _in_turn(_session(one_shot, desktop), lambda: (unlock.can_prompt_here(), call(unlock)))
    _answer(desktop, method, '424242', responder=lambda: desktop)
    worker.join(5)
    assert out['result'] == (True, '424242')


def test_a_one_shot_turn_with_no_other_viewer_is_unavailable_at_once():
    """Headless stays headless: only the ``chat -q`` client is attached, it declines, and the tool reports
    prompt_unavailable (not a decline) without waiting for the card's deadline."""
    one_shot = _OneShotClient()
    started = time.monotonic()
    worker, out = _in_turn(_session(one_shot), _save_login)
    worker.join(10)
    assert time.monotonic() - started < 5
    assert out['result']['error_type'] == 'prompt_unavailable'
    wait_until(lambda: any(f.get('params', {}).get('type') == 'request.cancel' for f in one_shot.frames),
               what='request.cancel')  # the fanout writes on its own thread


def test_a_one_shot_turn_with_nobody_attached_refuses_before_asking():
    from agent.vault_backends import unlock
    worker, out = _in_turn(_session(), lambda: (unlock.can_prompt_here(), _save_login()))
    worker.join(5)
    can, result = out['result']
    assert can is False and result['error_type'] == 'prompt_unavailable'


def test_cron_never_asks_even_with_a_viewer_attached(monkeypatch):
    from agent.vault_backends import unlock
    monkeypatch.setenv('HERMES_CRON_SESSION', '1')
    desktop = _Peer()
    worker, out = _in_turn(_session(desktop), lambda: (unlock.can_prompt_here(), _save_login()))
    worker.join(5)
    can, result = out['result']
    assert can is False and result['error_type'] == 'prompt_unavailable'
    assert desktop.request('vault.save_login') is None


def test_a_person_typed_turn_still_asks_the_desktop():
    """Unchanged: a turn Colin typed in the Desktop (not one-shot) opens the card there."""
    desktop = _Peer()
    worker, out = _in_turn(_session(desktop), _save_login, finite=False)
    _answer(desktop, 'vault.save_login', '')
    worker.join(5)
    assert out['result']['error_type'] == 'save_declined'


def test_a_viewer_without_the_card_does_not_close_it_on_the_desktop():
    """Any turn: a second client attached to the chat that has no vault card (an older app answering
    ``-32601``) declines for itself; the Desktop's answer still arrives."""
    from agent.vault_backends import unlock
    from gateway.session_server_requests import resolve
    desktop, other = _Peer(), _Peer()
    worker, out = _in_turn(_session(other, desktop), lambda: unlock.get_code_prompt_callback()('example.com', ''),
                           finite=False)
    wait_until(lambda: other.request('vault.code') is not None, what='vault.code request')
    assert resolve({'jsonrpc': '2.0', 'id': other.request('vault.code')['id'],
                    'error': {'code': -32601, 'message': 'unknown method'}}, responder=lambda: other)
    time.sleep(0.3)
    assert worker.is_alive()
    _answer(desktop, 'vault.code', '777001', responder=lambda: desktop)
    worker.join(5)
    assert out['result'] == '777001'


def test_tool_workers_inherit_the_viewer_reach_on_a_one_shot_turn():
    from agent.vault_backends import unlock
    from tools.context import propagate_context_to_thread
    desktop = _Peer()
    seen = {}

    def turn_body():
        inner = threading.Thread(target=propagate_context_to_thread(lambda: seen.update(can=unlock.can_prompt_here())))
        inner.start()
        inner.join(5)
        return seen
    worker, out = _in_turn(_session(desktop), turn_body)
    worker.join(5)
    assert out['result']['can'] is True


def test_an_unattended_one_shot_never_asks_even_with_a_viewer_attached():
    """``hermes -z`` auto-approves because nobody answers: it must not park on a card either."""
    from agent.vault_backends import unlock
    desktop = _Peer()
    worker, out = _in_turn(_session(desktop), lambda: (unlock.can_prompt_here(), _save_login()), unattended=True)
    worker.join(5)
    can, result = out['result']
    assert can is False and result['error_type'] == 'prompt_unavailable'
    assert desktop.request('vault.save_login') is None


def test_the_desktop_closing_after_the_one_shot_declined_ends_the_wait_early(monkeypatch):
    """The only viewer that could answer detaches: the prompt is unavailable after a short grace (a reload
    that re-attaches keeps the card), not at the 180 s deadline."""
    from gateway import session_server_requests
    monkeypatch.setattr(session_server_requests, 'DECLINED_GRACE_S', 0.5)
    desktop, one_shot = _Peer(), _OneShotClient()
    turn = _session(one_shot, desktop)
    events = turn._approval_owner[0].sessions['s1'].event_stream
    started = time.monotonic()
    worker, out = _in_turn(turn, _save_login)
    wait_until(lambda: desktop.request('vault.save_login') is not None, what='desktop request')
    time.sleep(0.3)
    assert worker.is_alive()  # the one-shot client declined; the Desktop still has the card
    events.fanout.detach(desktop)
    worker.join(10)
    assert time.monotonic() - started < 5
    assert out['result']['error_type'] == 'prompt_unavailable'
    # It ended because nobody could answer, not at the deadline: renderers must not say "timed out".
    wait_until(lambda: any(f.get('params', {}).get('type') == 'request.cancel' for f in one_shot.frames),
               what='request.cancel')
    cancel = next(f for f in one_shot.frames if f.get('params', {}).get('type') == 'request.cancel')
    assert cancel['params']['payload']['reason'] == 'resolved'


def test_a_reload_within_the_grace_keeps_the_card(monkeypatch):
    from gateway import session_server_requests
    monkeypatch.setattr(session_server_requests, 'DECLINED_GRACE_S', 1.5)
    desktop, one_shot = _Peer(), _OneShotClient()
    turn = _session(one_shot, desktop)
    events = turn._approval_owner[0].sessions['s1'].event_stream
    worker, out = _in_turn(turn, _save_login)
    wait_until(lambda: desktop.request('vault.save_login') is not None, what='desktop request')
    events.fanout.detach(desktop)
    time.sleep(0.5)
    events.fanout.attach(desktop)
    time.sleep(1.5)
    assert worker.is_alive()
    _answer(desktop, 'vault.save_login', '', responder=lambda: desktop)
    worker.join(5)
    assert out['result']['error_type'] == 'save_declined'
