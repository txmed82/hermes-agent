"""``browser_vault enter_code`` reaches a code page that the driven tab opened as a popup window, in a real Chrome.

Google's "Confirm it's you" (ads.google.com: Access and security > Add user > Send invitation > Confirm) opens
accounts.google.com's "Verify it's you" code page with ``window.open``. The agent still drives the opener, so
the vault has to find the code box in the popup (``TargetInfo.openerId``), on the popup's own origin, and type
the code there, not into the opener. The popup's box is shaped like Google's: one tel box labelled "Enter the
code" after a "G-" prefix, which only the sole-box rule takes.

A real headless Chrome serves two origins (127.0.0.1 for the opener, localhost for the popup) from one local
HTTP server; the popup opens on a real click. The code is synthetic and comes from a stub of the user's prompt.

Opt-in like the other real-browser tests:
    HERMES_E2E_BROWSER=1 scripts/run_tests.sh -m integration tests/tools/test_browser_vault_popup_window_e2e.py
"""

from __future__ import annotations

import http.server
import json
import os
import shutil
import subprocess
import threading
import time
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

CODE = "604217"  # synthetic
_MAC_CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def _chrome() -> str | None:
    for name in ("google-chrome", "chromium", "chromium-browser"):
        if path := shutil.which(name):
            return path
    return _MAC_CHROME if os.path.exists(_MAC_CHROME) else None


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(os.environ.get("HERMES_E2E_BROWSER", "").strip() != "1",
                       reason="real-browser E2E: set HERMES_E2E_BROWSER=1 to opt in"),
    pytest.mark.skipif(_chrome() is None, reason="Chrome/Chromium not installed"),
]

_OPENER = """<!doctype html><title>Access and security</title>
<input type="search" aria-label="Search" name="q">
<button id="confirm" style="position:fixed;left:10px;top:60px;width:120px;height:40px"
  onclick="window.open('__POPUP__', 'verify', 'popup,width=480,height=640')">Confirm</button>"""

_POPUP = """<!doctype html><title>Verify it's you</title>
<form><div>Enter the 6-digit code Google just sent to your phone</div>
<div><span>G-</span><input type="tel" name="Pin" id="idvPin" aria-label="Enter the code" pattern="[0-9 ]*"></div>
<button type="button">Next</button></form>"""


@pytest.fixture
def site():
    """One HTTP server: ``/opener`` (served to 127.0.0.1) opens ``/verify`` on localhost, another origin."""
    pages: dict[str, str] = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 -- http.server's name
            body = pages.get(self.path.split("?", 1)[0], "").encode()
            self.send_response(200 if body else 404)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    pages["/opener"] = _OPENER.replace("__POPUP__", f"http://localhost:{port}/verify")
    pages["/verify"] = _POPUP
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield SimpleNamespace(opener=f"http://127.0.0.1:{port}/opener", popup_origin=f"http://localhost:{port}")
    finally:
        server.shutdown()


@pytest.fixture
def chrome(tmp_path):
    profile = str(tmp_path / "chrome-profile")
    proc = subprocess.Popen([_chrome(), "--remote-debugging-port=0", f"--user-data-dir={profile}", "--no-first-run",
                             "--no-default-browser-check", "--headless=new", "--disable-gpu"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ws_url = None
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline and ws_url is None:
        try:
            port = int((Path(profile) / "DevToolsActivePort").read_text(encoding="utf-8").splitlines()[0])
            import urllib.request
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/version", timeout=1) as r:
                ws_url = json.loads(r.read().decode())["webSocketDebuggerUrl"]
        except Exception:  # noqa: BLE001 -- not up yet
            time.sleep(0.25)
    try:
        if ws_url is None:
            pytest.fail("Chrome did not expose CDP in time")
        yield ws_url
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:  # noqa: BLE001
            proc.kill()


class _Driver:
    """The test's own CDP connection: what browser_exec does for the agent (open the tab, click Confirm)."""

    def __init__(self, ws_url: str) -> None:
        from websockets.sync.client import connect

        self.ws = connect(ws_url, max_size=None)
        self.next = 0

    def call(self, method: str, params: dict | None = None, session: str | None = None) -> dict:
        self.next += 1
        msg = {"id": self.next, "method": method, "params": params or {}}
        if session:
            msg["sessionId"] = session
        self.ws.send(json.dumps(msg))
        while True:
            reply = json.loads(self.ws.recv(timeout=10))
            if reply.get("id") == self.next:
                assert "error" not in reply, reply
                return reply["result"]

    def pages(self) -> list[dict]:
        return [t for t in self.call("Target.getTargets")["targetInfos"] if t["type"] == "page"]

    def value(self, target_id: str, expression: str):
        sid = self.call("Target.attachToTarget", {"targetId": target_id, "flatten": True})["sessionId"]
        try:
            return self.call("Runtime.evaluate", {"expression": expression, "returnByValue": True},
                             sid)["result"].get("value")
        finally:
            self.call("Target.detachFromTarget", {"sessionId": sid})


def _open_popup(driver: _Driver, opener_url: str) -> tuple[str, str]:
    """Open the opener tab, click its Confirm button for real, and wait for the popup it opens."""
    opener = driver.call("Target.createTarget", {"url": opener_url})["targetId"]
    sid = driver.call("Target.attachToTarget", {"targetId": opener, "flatten": True})["sessionId"]
    deadline = time.monotonic() + 15
    while driver.call("Runtime.evaluate", {"expression": "document.readyState", "returnByValue": True},
                      sid)["result"].get("value") != "complete":
        assert time.monotonic() < deadline
        time.sleep(0.1)
    popups: list = []
    for _attempt in range(5):  # a first click can land before the page takes input; click again until it opens
        for kind in ("mousePressed", "mouseReleased"):
            driver.call("Input.dispatchMouseEvent",
                        {"type": kind, "x": 60, "y": 80, "button": "left", "clickCount": 1}, sid)
        wait = time.monotonic() + 3
        while time.monotonic() < wait and not popups:
            popups = [t for t in driver.pages() if t.get("openerId") == opener and "/verify" in t["url"]]
            time.sleep(0.1)
        if popups:
            break
    driver.call("Target.detachFromTarget", {"sessionId": sid})
    assert popups, driver.pages()
    deadline = time.monotonic() + 15
    while not driver.value(popups[0]["targetId"], "!!document.getElementById('idvPin')"):
        assert time.monotonic() < deadline, driver.pages()
        time.sleep(0.1)
    return opener, popups[0]["targetId"]


def _enter_code(sup, handle: str = "", meta=None) -> dict:
    from agent.vault_backends import unlock as unlock_mod
    from tools import browser_vault_tool

    asked: list = []
    unlock_mod.set_code_prompt_callback(lambda site, hint: asked.append(site) or CODE)
    try:
        with ExitStack() as stack:
            stack.enter_context(patch("agent.vault_backends.unlock.can_prompt_here", return_value=True))
            stack.enter_context(patch.object(browser_vault_tool, "_ensure_supervisor", return_value=sup))
            stack.enter_context(patch.object(browser_vault_tool, "_page_backend", return_value=None))
            stack.enter_context(patch.object(browser_vault_tool, "_bot_desktop_browser_session", return_value=False))
            stack.enter_context(patch.object(browser_vault_tool, "_confirm_code_submit", return_value=False))
            if meta is not None:
                stack.enter_context(patch.object(browser_vault_tool, "_saved_login",
                                                 return_value=(SimpleNamespace(name="local"), meta)))
                stack.enter_context(patch.object(browser_vault_tool, "write_backend_code", return_value=None))
            out = json.loads(browser_vault_tool.browser_vault_enter_code(handle, task_id="t"))
    finally:
        unlock_mod.set_code_prompt_callback(None)
    out["asked"] = asked
    return out


@pytest.mark.parametrize("saved", [False, True], ids=["user-code", "saved-login-on-the-popup-origin"])
def test_the_code_lands_in_the_popup_the_driven_tab_opened(chrome, site, saved):
    from agent.vault_store import VaultItemMeta
    from browser.supervisor import _SupervisorRegistry

    driver = _Driver(chrome)
    registry = _SupervisorRegistry()
    try:
        opener, popup = _open_popup(driver, site.opener)
        sup = registry.get_or_start("t", chrome, start_timeout=10)
        sup.set_driven_target(opener)  # the agent drives the opener; it never switched to the popup
        meta = VaultItemMeta(id="vault_popup", kind="login", label="Google", origin=site.popup_origin,
                             created_at="2026-01-01T00:00:00Z") if saved else None
        out = _enter_code(sup, "vault_popup" if saved else "", meta)
        assert out["success"] is True, out
        assert out["origin"] == site.popup_origin and out["filled_fields"] == 1 and "frame" not in out
        assert out["asked"] == [site.popup_origin.split("://", 1)[1]]
        assert CODE not in json.dumps({k: v for k, v in out.items() if k != "asked"})
        assert driver.value(popup, "document.getElementById('idvPin').value") == CODE
        assert driver.value(opener, "document.querySelector('input[name=q]').value") == ""
        # Every stamp of the inspection was removed from the popup again.
        assert driver.value(popup, "[...document.querySelectorAll('*')].some((e) => [...e.attributes]"
                                   ".some((a) => a.name.startsWith('data-hermes-vault')))") is False
    finally:
        registry.stop_all()
        driver.ws.close()


def test_a_saved_login_for_the_openers_site_never_reaches_the_popup(chrome, site):
    """Origin rules are unchanged: a login saved for the opener's origin is not minted or typed into a popup
    on another origin, and the code is never asked for."""
    from agent.vault_store import VaultItemMeta
    from browser.supervisor import _SupervisorRegistry

    driver = _Driver(chrome)
    registry = _SupervisorRegistry()
    try:
        opener, popup = _open_popup(driver, site.opener)
        sup = registry.get_or_start("t", chrome, start_timeout=10)
        sup.set_driven_target(opener)
        meta = VaultItemMeta(id="vault_opener", kind="login", label="Ads", origin=site.opener.rsplit("/", 1)[0],
                             created_at="2026-01-01T00:00:00Z")
        out = _enter_code(sup, "vault_opener", meta)
        assert out["success"] is False and out["error_type"] == "no_code_field" and out["asked"] == []
        assert driver.value(popup, "document.getElementById('idvPin').value") == ""
    finally:
        registry.stop_all()
        driver.ws.close()


def test_the_code_tab_probe_knows_googles_box_by_its_name_alone(chrome, site):
    """The probe that picks a code tab matches a box named like Google's (``Pin``/``idvPin``) even with no
    label, and a run-together name that only contains "pin" ("shippingInfo") does not make a code tab."""
    from tools.browser_vault_tool import _TAB_PROBES

    driver = _Driver(chrome)
    try:
        _opener, popup = _open_popup(driver, site.opener)
        probe = _TAB_PROBES["otp"]
        unlabelled = "(document.getElementById('idvPin').removeAttribute('aria-label'), " + probe + ")"
        assert driver.value(popup, unlabelled) is True
        renamed = ("(() => { const e = document.getElementById('idvPin'); e.removeAttribute('aria-label'); "
                   "e.name = 'shippingInfo'; e.id = 'shippingInfo'; return " + probe + "; })()")
        assert driver.value(popup, renamed) is False
    finally:
        driver.ws.close()


def test_a_popup_with_a_textarea_beside_the_box_is_more_than_a_code_step(chrome, site):
    """The inspection reads <input> and <select> only; a rendered textarea beside the one box still means the
    page is not just a code step, so nothing is asked and nothing is typed."""
    from browser.supervisor import _SupervisorRegistry

    driver = _Driver(chrome)
    registry = _SupervisorRegistry()
    try:
        opener, popup = _open_popup(driver, site.opener)
        driver.value(popup, "document.querySelector('form').appendChild(document.createElement('textarea')) && true")
        sup = registry.get_or_start("t", chrome, start_timeout=10)
        sup.set_driven_target(opener)
        out = _enter_code(sup)
        assert out["success"] is False and out["error_type"] == "no_code_field" and out["asked"] == []
        assert driver.value(popup, "document.getElementById('idvPin').value") == ""
    finally:
        registry.stop_all()
        driver.ws.close()
