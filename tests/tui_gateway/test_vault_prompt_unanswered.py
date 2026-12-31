"""A vault prompt no client answered is reported as unavailable, never as the user's decline (#135420).

The real TUI gateway bridge (``_wire_callbacks``) asks the renderer with ``vault.save_login``,
``vault.code`` and ``vault.unlock_prompt`` server requests. A client that cannot show the card answers
with an error (or never answers); that used to reach ``browser_vault`` as the same empty answer the
card's decline sends, so the agent was told "the user declined ... do not ask again" for a prompt
nobody saw.
"""

import json
import sys
import threading
from unittest.mock import patch

import pytest

UNANSWERED = {"error": {"code": -32601, "message": "method not found"}}  # no card on this client
DECLINED = {"result": {"value": ""}}  # the card answered: the user declined


@pytest.fixture
def wired(monkeypatch):
    """The real server's callbacks for one session; yields a setter for the client's response."""
    from hermes_cli import banner

    # The real server binds callbacks on import; isolate only its process-wide side effects.
    monkeypatch.setattr(banner, "prefetch_update_check", lambda: None)
    monkeypatch.setattr(sys, "stdout", sys.stdout)
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    monkeypatch.setattr(threading, "excepthook", threading.excepthook)
    from tui_gateway import server, server_requests
    from agent.vault_backends import unlock
    from tools import project_tools, skills_tool, terminal_tool

    monkeypatch.setattr(terminal_tool, "_callback_tls", threading.local())
    monkeypatch.setattr(unlock, "_callback_tls", threading.local())
    monkeypatch.setattr(unlock, "_current_session_tls", threading.local())
    monkeypatch.setattr(project_tools, "_workspace_callback", None)
    monkeypatch.setattr(skills_tool, "_secret_capture_callback", None)

    sid = "vault-prompt-unanswered"
    monkeypatch.setitem(server._sessions, sid, {"session_key": "vault-prompt-conversation", "source": "tui"})
    response = {}

    def answer(frame):
        if str(frame.get("method", "")).startswith("vault."):
            assert server_requests.resolve_response({"jsonrpc": "2.0", "id": frame["id"], **response})
        return True

    monkeypatch.setattr(server, "write_json", answer)
    try:
        server._wire_callbacks(sid)
        yield response.update
    finally:
        server_requests.reset_for_tests()


@pytest.mark.parametrize(("response", "error_type"), [(UNANSWERED, "prompt_unavailable"),
                                                      (DECLINED, "save_declined")])
def test_save_login_reports_an_unanswered_card_as_unavailable(wired, tmp_path, response, error_type):
    from agent.vault_store import VaultStore
    from tools import browser_vault_tool

    wired(response)
    store = VaultStore(base_dir=tmp_path / "vault")
    with patch("agent.vault_store.get_vault_store", return_value=store), \
            patch.object(browser_vault_tool, "_focus_bound_origin", return_value=None), \
            patch.object(browser_vault_tool, "_current_page_origin", return_value="https://acme.test"):
        out = json.loads(browser_vault_tool.browser_vault_save_login(task_id="t"))

    assert (out["success"], out["error_type"]) == (False, error_type)
    assert store.list_items() == []


class _LockedManager:
    name, display_name, needs_unlock = "bitwarden", "Bitwarden", True

    def is_unlocked(self):
        return False

    def unlock(self, master):
        raise AssertionError("nothing may be unlocked without a master password")


def _enter_code():
    from tools import browser_vault_tool
    controls = [{"index": 0, "type": "text", "name": "otp", "label": "Code", "autocomplete": "one-time-code"}]

    def page(task_id, expr):
        return {"success": True, "result": json.dumps(controls) if "querySelectorAll" in expr
                else "https://acme.test/mfa"}
    with patch.object(browser_vault_tool, "_focus_bound_origin", lambda *a, **k: None), \
            patch.object(browser_vault_tool, "_eval_js", side_effect=page), \
            patch.object(browser_vault_tool, "_eval_js_secret", side_effect=AssertionError("no code to write")):
        return json.loads(browser_vault_tool.browser_vault_enter_code(task_id="t"))


def _unlock():
    from tools import browser_vault_tool
    with patch("agent.vault_backends.enabled_backends", return_value=[_LockedManager()]):
        return json.loads(browser_vault_tool.browser_vault_unlock("bitwarden"))


@pytest.mark.parametrize(("call", "response", "error_type"), [
    (_enter_code, UNANSWERED, "prompt_unavailable"),
    (_enter_code, DECLINED, "code_declined"),
    (_unlock, UNANSWERED, "prompt_unavailable"),
    (_unlock, DECLINED, "unlock_cancelled"),
])
def test_code_and_unlock_prompts_report_an_unanswered_card_as_unavailable(wired, call, response, error_type):
    wired(response)
    out = call()
    assert (out["success"], out["error_type"]) == (False, error_type)


@pytest.fixture
def phone_only(monkeypatch):
    """The session's only attached client is a phone app without the vault cards: it declines every vault
    request with NOT_SHOWN_CODE (Pantheon before 1.12.0). Yields the frames the server sent."""
    from hermes_cli import banner

    monkeypatch.setattr(banner, "prefetch_update_check", lambda: None)
    monkeypatch.setattr(sys, "stdout", sys.stdout)
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    monkeypatch.setattr(threading, "excepthook", threading.excepthook)
    from tui_gateway import server, server_requests
    from agent.vault_backends import unlock
    from tools import project_tools, skills_tool, terminal_tool

    monkeypatch.setattr(terminal_tool, "_callback_tls", threading.local())
    monkeypatch.setattr(unlock, "_callback_tls", threading.local())
    monkeypatch.setattr(unlock, "_current_session_tls", threading.local())
    monkeypatch.setattr(project_tools, "_workspace_callback", None)
    monkeypatch.setattr(skills_tool, "_secret_capture_callback", None)
    sid = "vault-phone-only"
    phone = object()
    monkeypatch.setitem(server._sessions, sid, {"session_key": "vault-phone-conversation", "source": "tui"})
    monkeypatch.setattr(server_requests, "_clients", lambda s: [phone] if s == sid else [])
    sent = []

    def decline(frame):
        sent.append(frame)
        if "method" in frame and "id" in frame:
            server_requests.resolve_response({"jsonrpc": "2.0", "id": frame["id"], "error": {
                "code": server_requests.NOT_SHOWN_CODE, "message": "Not shown in the mobile app"}}, phone)
        return True

    monkeypatch.setattr(server, "write_json", decline)
    try:
        server._wire_callbacks(sid)
        yield sid, sent
    finally:
        server_requests.reset_for_tests()


def test_a_code_card_every_client_declined_is_unavailable_and_nothing_is_typed(phone_only):
    """Live failure: the phone's NOT_SHOWN decline settled vault.code with the not-shown refusal text as its
    ``value``, and enter_code typed that (stripped to letters) into Google's Code box."""
    _sid, sent = phone_only
    out = _enter_code()  # its _eval_js_secret raises if anything is written
    assert (out["success"], out["error_type"]) == (False, "prompt_unavailable")
    assert [f["method"] for f in sent if "method" in f and "id" in f] == ["vault.code"]


@pytest.mark.parametrize("method", ["vault.code", "vault.unlock_prompt", "sudo", "secret"])
def test_a_person_prompt_every_client_declined_settles_unanswered(phone_only, method):
    from tui_gateway import server_requests

    sid, _sent = phone_only
    assert server_requests.send(method, sid, {}, timeout=5) is None


def test_the_code_card_carries_the_button_and_returns_the_choice(wired):
    from agent.vault_backends import unlock

    seen = {}
    wired({"result": {"value": "604217", "submit": True}})
    from tui_gateway import server
    real = server.write_json

    def spy(frame):
        if frame.get("method") == "vault.code":
            seen.update(frame["params"])
        return real(frame)

    with patch.object(server, "write_json", spy):
        answer = unlock.ask_code(unlock.get_code_prompt_callback(), "ads.google.com", "", submit_label="Verify")
    assert seen["submit_label"] == "Verify"
    assert answer == unlock.CodeAnswer("604217", True)
    # Without a button the card is the old one and its answer the bare code.
    assert unlock.get_code_prompt_callback()("ads.google.com", "") == "604217"
