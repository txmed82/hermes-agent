"""``CDPSupervisor.child_frames`` finds only the cross-origin frames that hang directly from the attached
page, and its pinned frame calls (``evaluate_frame``, ``frame_subframes``, ``insert_text_frame``) reach
only those frames, refusing once the page session, the page's document or the frame's document moved.

A real ``CDPSupervisor`` talks to a local WebSocket server that speaks just enough CDP: one page target
whose frame tree and out-of-process iframe targets each test sets, a fresh session per attach, and a
configurable answer to the page-side focus check. It records every command with its session.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time

import pytest

from browser.supervisor import _SupervisorRegistry

SHOP = "https://shop.example"
STRIPE = "https://js.stripe.com"
PAY = "https://pay.example"


def _frame(fid, origin, children=()):
    return {"frame": {"id": fid, "securityOrigin": origin, "url": origin + "/"}, "childFrames": list(children)}


class _FakeCDP:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict, str | None]] = []  # (method, params, sessionId)
        self.page_tree = _frame("main", SHOP)
        self.iframes: list[dict] = []  # Target.getTargets iframe entries
        self.frame_trees: dict[str, dict] = {}  # OOPIF target id -> its own frame tree
        self.owner_verdict: dict = {"focused": True}
        self.attaches = 0
        self.sessions: dict[str, str] = {}  # session id -> target id
        self.url = ""
        self.loop = asyncio.new_event_loop()
        ready = threading.Event()
        threading.Thread(target=self._serve, args=(ready,), daemon=True).start()
        assert ready.wait(5)

    def _serve(self, ready: threading.Event) -> None:
        from websockets.asyncio.server import serve

        async def main():
            async with serve(self._handle, "127.0.0.1", 0) as server:
                self.url = f"ws://127.0.0.1:{next(iter(server.sockets)).getsockname()[1]}/devtools/browser/x"
                ready.set()
                await asyncio.Event().wait()

        self.loop.run_until_complete(main())

    def push(self, event: dict) -> None:
        asyncio.run_coroutine_threadsafe(self.ws.send(json.dumps(event)), self.loop).result(5)

    def of(self, method: str) -> list[tuple[dict, str | None]]:
        return [(p, s) for m, p, s in self.calls if m == method]

    async def _handle(self, ws) -> None:
        self.ws = ws
        async for raw in ws:
            msg = json.loads(raw)
            method, params, sid = msg["method"], msg.get("params") or {}, msg.get("sessionId")
            self.calls.append((method, params, sid))
            result: dict = {}
            if method == "Target.getTargets":
                result = {"targetInfos": [{"targetId": "T1", "type": "page", "url": SHOP + "/checkout"}, *self.iframes]}
            elif method == "Target.attachToTarget":
                self.attaches += 1
                tid = params["targetId"]
                new = f"S{self.attaches}" if tid == "T1" else f"F{self.attaches}"
                self.sessions[new] = tid
                if tid != "T1":  # Chrome announces the attach before it answers
                    info = next(t for t in self.iframes if t["targetId"] == tid)
                    await ws.send(json.dumps({"method": "Target.attachedToTarget",
                                              "params": {"sessionId": new, "targetInfo": info, "waitingForDebugger": False}}))
                result = {"sessionId": new}
            elif method == "Page.getFrameTree":
                tid = self.sessions.get(sid)
                result = {"frameTree": self.page_tree if tid == "T1" else self.frame_trees.get(tid, _frame(tid, ""))}
            elif method == "Page.createIsolatedWorld":
                result = {"executionContextId": 100 + len(self.of("Page.createIsolatedWorld"))}
            elif method == "Runtime.evaluate":
                result = {"result": {"type": "string", "value": "ran"}}
            elif method == "DOM.getFrameOwner":
                result = {"backendNodeId": 7}
            elif method == "DOM.resolveNode":
                result = {"object": {"type": "object", "objectId": "owner-obj"}}
            elif method == "Runtime.callFunctionOn":
                result = {"result": {"type": "object", "value": self.owner_verdict}}
            await ws.send(json.dumps({"id": msg["id"], "result": result}))


@pytest.fixture
def env():
    cdp = _FakeCDP()
    reg = _SupervisorRegistry()
    sup = reg.get_or_start("t", cdp.url, start_timeout=5)
    try:
        yield sup, cdp
    finally:
        reg.stop_all()


def _iframe(tid, url, parent):
    return {"targetId": tid, "type": "iframe", "url": url, "parentFrameId": parent}


def _checkout(cdp):
    """The merchant page: a same-origin frame, a frame of an ad network, and frames on the wanted
    origins in every position."""
    cdp.page_tree = _frame("main", SHOP, [
        _frame("pay-local", PAY),                                  # in-process, under the top frame: yes
        _frame("same", SHOP, [_frame("pay-in-same", PAY)]),       # under a same-origin frame: yes
        _frame("ads", "https://ads.example", [_frame("pay-in-ads", PAY)]),  # under a foreign frame: no
        _frame("shop-again", SHOP),                                # the page's own origin: walked in-page, no
    ])
    cdp.iframes = [
        _iframe("O1", STRIPE + "/v3/elements-inner-card.html", "main"),     # yes
        _iframe("O2", STRIPE + "/v3/elements-inner-card.html", "ads"),      # inside a foreign frame: no
        _iframe("O3", STRIPE + "/v3/elements-inner-card.html", "other-tab-main"),  # another tab: no
        _iframe("O4", "https://evil.example/card", "main"),               # not a wanted origin: no
    ]


def test_only_direct_children_on_the_wanted_origins_are_registered(env):
    sup, cdp = env
    _checkout(cdp)
    out = sup.child_frames(sup.current_page_session(), SHOP, (STRIPE, PAY, SHOP))
    assert out["ok"] is True
    got = {(f["frame_id"], f["origin"], f["oopif"]) for f in out["frames"]}
    assert got == {("pay-local", PAY, False), ("pay-in-same", PAY, False), ("O1", STRIPE, True)}
    # Only the qualifying OOPIF was attached. Every card frame got the vault's isolated world (the OOPIF on
    # its own session), and so did each one's parent, for the focus check.
    page = sup.current_page_session()
    oopif_sid = next(s for s, t in cdp.sessions.items() if t == "O1")
    assert [p["targetId"] for p, s in cdp.of("Target.attachToTarget") if p["targetId"] != "T1"] == ["O1"]
    worlds = {(p["frameId"], s) for p, s in cdp.of("Page.createIsolatedWorld")}
    assert worlds == {("pay-local", page), ("pay-in-same", page), ("main", page), ("same", page), ("O1", oopif_sid)}
    assert all(p["worldName"] == "hermes-vault" for p, _ in cdp.of("Page.createIsolatedWorld"))


def test_an_oopif_session_holding_another_frame_is_not_registered(env):
    """The session attached to a target must hold that target's frame: its documents are counted
    under that id, and a mismatch would leave the keystroke's navigation check comparing nothing."""
    sup, cdp = env
    _checkout(cdp)
    cdp.frame_trees["O1"] = _frame("something-else", STRIPE)
    out = sup.child_frames(sup.current_page_session(), SHOP, (STRIPE,))
    assert out == {"ok": True, "frames": []}
    oopif_sid = next(s for s, t in cdp.sessions.items() if t == "O1")
    assert [p["sessionId"] for p, _ in cdp.of("Target.detachFromTarget")] == [oopif_sid]


def test_a_browser_that_does_not_name_parent_frames_lists_none(env):
    sup, cdp = env
    cdp.iframes = [{"targetId": "O1", "type": "iframe", "url": STRIPE + "/x"}]
    out = sup.child_frames(sup.current_page_session(), SHOP, (STRIPE,))
    assert out["ok"] is False and "parent frame" in out["error"]


def test_the_vault_attach_leaves_the_frame_routing_table_alone(env):
    """The vault's own session on a card frame is not recorded as the frame's routing session, so
    detaching it never clears the session ``browser_cdp(frame_id=)`` routes through."""
    sup, cdp = env
    _checkout(cdp)
    sup.child_frames(sup.current_page_session(), SHOP, (STRIPE,))
    vault_sid = next(s for s, t in cdp.sessions.items() if t == "O1")
    time.sleep(0.1)
    with sup._state_lock:
        assert all(f.cdp_session_id != vault_sid for f in sup._frames.values())


def test_a_navigation_on_the_vault_session_is_counted_but_not_routed(env):
    """The vault's card-frame session reports the frame's documents (counted for the keystroke check)
    but never becomes the session ``browser_cdp(frame_id=)`` routes the frame through."""
    sup, cdp = env
    _checkout(cdp)
    sup.child_frames(sup.current_page_session(), SHOP, (STRIPE,))
    vault_sid = next(s for s, t in cdp.sessions.items() if t == "O1")
    _navigated(sup, cdp, vault_sid, {"id": "O1", "url": STRIPE + "/next", "securityOrigin": STRIPE, "parentId": "main"})
    with sup._state_lock:
        assert sup._frame_navs["O1"] == 1
        assert all(f.cdp_session_id != vault_sid for f in sup._frames.values())


def test_frame_scripts_go_to_the_frame(env):
    sup, cdp = env
    _checkout(cdp)
    page = sup.current_page_session()
    sup.child_frames(page, SHOP, (STRIPE, PAY))
    oopif_sid = next(s for s, t in cdp.sessions.items() if t == "O1")
    assert sup.evaluate_frame("probe()", session_id=page, frame_id="O1")["result"] == "ran"
    assert sup.evaluate_frame("probe()", session_id=page, frame_id="pay-local")["ok"] is True
    evaluates = cdp.of("Runtime.evaluate")[-2:]
    worlds = {(p["frameId"], s): i for i, (p, s) in enumerate(cdp.of("Page.createIsolatedWorld"))}
    # Each in the vault's isolated world of that frame (the fake numbers its n-th world 100 + n).
    assert evaluates[0][1] == oopif_sid and evaluates[0][0]["contextId"] == 101 + worlds[("O1", oopif_sid)]
    assert evaluates[1][1] == page and evaluates[1][0]["contextId"] == 101 + worlds[("pay-local", page)]
    assert all(p["awaitPromise"] is False and p["returnByValue"] is True for p, _ in evaluates)


def test_an_unregistered_frame_is_refused(env):
    sup, cdp = env
    _checkout(cdp)
    page = sup.current_page_session()
    sup.child_frames(page, SHOP, (STRIPE,))
    before = len(cdp.of("Runtime.evaluate"))
    for frame_id in ("O3", "O4", "pay-in-ads", "main"):
        out = sup.evaluate_frame("probe()", session_id=page, frame_id=frame_id)
        assert out["ok"] is False and out["code"] == "frame_unknown"
    assert len(cdp.of("Runtime.evaluate")) == before


def test_frame_calls_are_refused_once_the_page_session_moved(env):
    sup, cdp = env
    _checkout(cdp)
    page = sup.current_page_session()
    sup.child_frames(page, SHOP, (STRIPE,))
    assert sup.focus_page(SHOP)["ok"] is True and sup.current_page_session() != page
    for out in (sup.evaluate_frame("probe()", session_id=page, frame_id="O1"),
                sup.insert_text_frame("4", session_id=page, frame_id="O1", document=0, page_origin=SHOP),
                sup.frame_subframes(session_id=page, frame_id="O1")):
        assert out["ok"] is False and out["code"] == "session_changed"
    assert cdp.of("Input.insertText") == []


def _navigated(sup, cdp, session_id, frame):
    cdp.push({"method": "Page.frameNavigated", "sessionId": session_id, "params": {"frame": frame}})
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        with sup._state_lock:
            if sup._frame_navs.get(frame["id"]):
                return
        time.sleep(0.01)
    raise AssertionError("the supervisor never saw the navigation")


def test_frame_calls_are_refused_once_the_page_navigated(env):
    sup, cdp = env
    _checkout(cdp)
    page = sup.current_page_session()
    sup.child_frames(page, SHOP, (STRIPE,))
    _navigated(sup, cdp, page, {"id": "main", "url": SHOP + "/next", "securityOrigin": SHOP})
    out = sup.evaluate_frame("probe()", session_id=page, frame_id="O1")
    assert out["ok"] is False and out["code"] == "document_changed"


def test_a_keystroke_goes_to_the_frame_whose_owner_holds_the_page_focus(env):
    sup, cdp = env
    _checkout(cdp)
    page = sup.current_page_session()
    sup.child_frames(page, SHOP, (STRIPE, PAY))
    oopif_sid = next(s for s, t in cdp.sessions.items() if t == "O1")
    document = sup.evaluate_frame("focusCheck()", session_id=page, frame_id="O1")["document"]
    assert sup.insert_text_frame("4242", session_id=page, frame_id="O1", document=document, page_origin=SHOP) == {"ok": True}
    local = sup.evaluate_frame("focusCheck()", session_id=page, frame_id="pay-local")["document"]
    assert sup.insert_text_frame("7", session_id=page, frame_id="pay-local", document=local, page_origin=SHOP) == {"ok": True}
    # An OOPIF on its own session; a frame in the page's process through the page session.
    assert [(p["text"], s) for p, s in cdp.of("Input.insertText")] == [("4242", oopif_sid), ("7", page)]
    # The owner check ran on the page, for that frame, with the bound origin, in the vault's world of the
    # frame's parent, BEFORE the key, and released its handle.
    assert [p["frameId"] for p, s in cdp.of("DOM.getFrameOwner")] == ["O1", "pay-local"]
    worlds = {(p["frameId"], s): i for i, (p, s) in enumerate(cdp.of("Page.createIsolatedWorld"))}
    assert [p["executionContextId"] for p, _ in cdp.of("DOM.resolveNode")] == [101 + worlds[("main", page)]] * 2
    order = [m for m, _p, _s in cdp.calls if m in ("DOM.getFrameOwner", "DOM.resolveNode", "Runtime.callFunctionOn",
                                                   "Runtime.releaseObject", "Input.insertText")]
    assert order == ["DOM.getFrameOwner", "DOM.resolveNode", "Runtime.callFunctionOn", "Runtime.releaseObject",
                     "Input.insertText"] * 2
    assert all(s == page for _p, s in cdp.of("DOM.getFrameOwner") + cdp.of("Runtime.callFunctionOn"))
    assert all(json.dumps(SHOP) in p["functionDeclaration"] for p, _ in cdp.of("Runtime.callFunctionOn"))
    assert len(cdp.of("Runtime.releaseObject")) == 2


@pytest.mark.parametrize("verdict, code", [({"focused": False}, "frame_not_focused"),
                                           ({"refused": "origin_changed", "found": "https://elsewhere.example"},
                                            "origin_changed"),
                                           ("not an object", "frame_not_focused")])
def test_no_keystroke_unless_the_page_focus_is_on_the_frame(env, verdict, code):
    sup, cdp = env
    _checkout(cdp)
    cdp.owner_verdict = verdict
    page = sup.current_page_session()
    sup.child_frames(page, SHOP, (STRIPE,))
    document = sup.evaluate_frame("focusCheck()", session_id=page, frame_id="O1")["document"]
    out = sup.insert_text_frame("4242", session_id=page, frame_id="O1", document=document, page_origin=SHOP)
    assert out["ok"] is False and out["code"] == code
    assert cdp.of("Input.insertText") == []


def test_no_keystroke_into_a_frame_that_navigated_after_its_check(env):
    sup, cdp = env
    _checkout(cdp)
    page = sup.current_page_session()
    sup.child_frames(page, SHOP, (STRIPE,))
    oopif_sid = next(s for s, t in cdp.sessions.items() if t == "O1")
    document = sup.evaluate_frame("focusCheck()", session_id=page, frame_id="O1")["document"]
    _navigated(sup, cdp, oopif_sid, {"id": "O1", "url": STRIPE + "/other", "securityOrigin": STRIPE,
                                     "parentId": "main"})
    out = sup.insert_text_frame("4242", session_id=page, frame_id="O1", document=document, page_origin=SHOP)
    assert out["ok"] is False and out["code"] == "document_changed"
    assert cdp.of("Input.insertText") == []


def test_subframes_count_every_frame_inside_the_card_frame(env):
    sup, cdp = env
    _checkout(cdp)
    cdp.page_tree["childFrames"][0]["childFrames"] = [_frame("pay-inner", PAY)]
    cdp.frame_trees["O1"] = _frame("O1", STRIPE, [_frame("stripe-inner", STRIPE)])
    cdp.iframes.append(_iframe("O5", "https://hcaptcha.example/x", "O1"))
    page = sup.current_page_session()
    sup.child_frames(page, SHOP, (STRIPE, PAY))
    assert sup.frame_subframes(session_id=page, frame_id="O1") == {"ok": True, "count": 2}
    assert sup.frame_subframes(session_id=page, frame_id="pay-local") == {"ok": True, "count": 1}
    assert sup.frame_subframes(session_id=page, frame_id="pay-in-same") == {"ok": True, "count": 0}


def test_a_card_frame_no_longer_in_its_tree_lists_nothing(env):
    """The OOPIF's session now holds another frame at its root: no count (the caller types nothing)."""
    sup, cdp = env
    _checkout(cdp)
    page = sup.current_page_session()
    sup.child_frames(page, SHOP, (STRIPE,))
    cdp.frame_trees["O1"] = _frame("replaced", STRIPE, [_frame("x", STRIPE)])
    out = sup.frame_subframes(session_id=page, frame_id="O1")
    assert out["ok"] is False and "not in its frame tree" in out["error"]


def test_release_lets_the_frames_go(env):
    sup, cdp = env
    _checkout(cdp)
    page = sup.current_page_session()
    sup.child_frames(page, SHOP, (STRIPE,))
    oopif_sid = next(s for s, t in cdp.sessions.items() if t == "O1")
    sup.release_child_frames(page)
    assert [p["sessionId"] for p, _ in cdp.of("Target.detachFromTarget")] == [oopif_sid]
    assert sup.evaluate_frame("probe()", session_id=page, frame_id="O1")["code"] == "frame_unknown"
