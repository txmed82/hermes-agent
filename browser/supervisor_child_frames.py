"""Cross-origin child frames of the attached page, for the vault's card fill.

A payment processor hosts its card fields in its own frame inside the merchant's page (Stripe
Elements on ``https://js.stripe.com``), and Google Ads billing embeds the add-card form of
``https://payments.google.com``. The page's own scripts cannot see into such a frame, so the vault
runs its frame scripts there through the browser, in an isolated world of the frame: for an
out-of-process frame (OOPIF, another site) on a session this supervisor attaches to it, for a
cross-origin frame in the page's own process (same site, another origin) on the page session.

Every frame is registered against the page session it was found on and the top-level document that
session held then. Each later call names both and is refused once the supervisor moved to another
page session, the page committed another document, or (for a keystroke) the frame committed another
document since the script that checked it. Which frames qualify, and on which origins, is the
caller's decision (``tools.browser_vault_tool``); this module only finds, pins and reaches them.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Optional

logger = logging.getLogger("browser.supervisor")

# At most this many frames are attached per lookup: a page that embeds more card frames than that is
# not a checkout this fill understands, and each attach costs a round trip.
CHILD_FRAMES_MAX = 8

# The isolated world every vault script runs in inside a card frame, and the page-side focus check in
# the frame's parent: the DOM is shared with the page's own scripts, its prototypes and globals are not,
# so a page or frame script cannot patch what the vault's scripts call or read.
_VAULT_WORLD = "hermes-vault"

# Runs on the page (``Runtime.callFunctionOn`` with ``this`` = the frame's owner element): the top page is
# still on the bound origin and its focus, followed through open shadow roots and same-origin frames,
# rests on this frame element. Only then can a keystroke sent to the frame land in it.
_OWNER_FOCUSED_JS = """function () {
  "use strict";
  let top;
  try {
    top = window.top;
    if (top.location.origin !== __ORIGIN__) return { __proto__: null, refused: "origin_changed", found: top.location.origin };
  } catch (_) { return { __proto__: null, refused: "origin_changed", found: null }; }
  let active = top.document.activeElement;
  for (;;) {
    if (active === this) break;
    if (active && active.shadowRoot && active.shadowRoot.activeElement) { active = active.shadowRoot.activeElement; continue; }
    if (active && (active.tagName === "IFRAME" || active.tagName === "FRAME")) {
      let inner = null;
      try { inner = active.contentWindow.location.origin === top.location.origin ? active.contentDocument : null; }
      catch (_) { inner = null; }
      if (inner && inner.activeElement) { active = inner.activeElement; continue; }
    }
    break;
  }
  return { __proto__: null, focused: active === this };
}"""


@dataclass(frozen=True)
class ChildFrame:
    """A cross-origin frame of a page session, as registered by ``child_frames``."""

    frame_id: str
    origin: str
    page_session_id: str
    page_document: int  # the page session's top-level document count when it was found
    context_id: int = 0  # the vault's isolated world in the frame (on ``session_id`` or the page session)
    owner_context_id: int = 0  # the vault's isolated world in the frame's parent, for the focus check
    session_id: Optional[str] = None  # OOPIF: the session this supervisor attached to it


def runtime_value(response: Any) -> dict[str, Any]:
    """``{"ok": True, "result", "result_type"}`` from a ``Runtime.evaluate`` / ``callFunctionOn``
    reply, or ``{"ok": False, "error"}`` when the script threw."""
    payload = response.get("result", {}) if isinstance(response, dict) else {}
    details = payload.get("exceptionDetails")
    if details:
        text = details.get("text") or "JavaScript exception"
        description = (details.get("exception") or {}).get("description")
        return {"ok": False, "error": f"{text}: {description}" if description else text}
    obj = payload.get("result", {})
    kind = obj.get("type", "undefined")
    if "value" in obj:
        value = obj["value"]
    elif kind == "undefined":
        value = None
    else:
        value = obj.get("description") or obj.get("unserializableValue")
    return {"ok": True, "result": value, "result_type": kind}


def _origin_of(url: str) -> str:
    from agent.vault_store import normalize_origin
    try:
        return normalize_origin(url)
    except Exception:  # health: allow BLE001 -- about:blank, data: and opaque origins have none
        return ""


def _tree_nodes(tree: dict[str, Any]) -> dict[str, tuple[Optional[str], str]]:
    """frame id -> (parent frame id, normalized origin) for every frame of a ``Page.getFrameTree``."""
    nodes: dict[str, tuple[Optional[str], str]] = {}
    stack: list[tuple[dict[str, Any], Optional[str]]] = [(tree, None)]
    while stack:
        node, parent = stack.pop()
        frame = node.get("frame") or {}
        fid = frame.get("id")
        if fid:
            nodes[fid] = (parent, _origin_of(str(frame.get("securityOrigin") or frame.get("url") or "")))
        stack.extend((child, fid) for child in node.get("childFrames") or [])
    return nodes


class ChildFrameMixin:
    """Child-frame lookup and pinned frame calls for ``CDPSupervisor`` (sync bridges onto its loop)."""

    # ── lookup ────────────────────────────────────────────────────────────────

    def child_frames(self, session_id: str, page_origin: str, origins: tuple[str, ...], *,
                     timeout: float = 5.0) -> dict[str, Any]:
        """Find and register the cross-origin frames on ``origins`` that hang DIRECTLY from the page on
        ``session_id``: from its top frame, or from a same-origin frame of ``page_origin`` (the parts of
        the page the vault's page scripts walk). A frame inside another cross-origin frame, a frame in
        another tab, and a frame the browser cannot attribute to a parent never qualify; the frame's
        origin is read from the browser (``securityOrigin`` / the target URL) and asserted again inside
        every script the vault runs there.

        Returns ``{"ok": True, "frames": [{"frame_id", "origin", "oopif"}]}`` or ``{"ok": False, "error",
        "code"?}``. Earlier registrations for the session are released first. Never raises.
        """
        from browser.supervisor import _SESSION_CHANGED, _err, _fail, _schedule

        loop = self._loop
        if loop is None or not loop.is_running():
            return _fail("supervisor loop is not running")
        if self.current_page_session() != session_id or not session_id:
            return _fail(_SESSION_CHANGED, code="session_changed")
        wanted = {o for o in origins if o and o != page_origin}

        async def _find() -> dict[str, Any]:
            await self._release_child_frames(session_id, timeout=timeout)
            with self._state_lock:
                document = self._documents.get(session_id, 0)
            tree = (await self._cdp("Page.getFrameTree", session_id=session_id, timeout=timeout)
                    ).get("result", {}).get("frameTree") or {}
            nodes = _tree_nodes(tree)
            main = (tree.get("frame") or {}).get("id")
            if not main:
                return _fail("the page reported no frame tree")
            walked, grew = {main}, True
            while grew:  # same-origin frames of the bound origin under a walked frame are walked too
                grew = False
                for fid, (parent, origin) in nodes.items():
                    if fid not in walked and parent in walked and origin == page_origin:
                        walked.add(fid)
                        grew = True
            local = [(fid, origin) for fid, (parent, origin) in nodes.items()
                     if parent in walked and origin in wanted]
            targets = (await self._cdp("Target.getTargets", timeout=timeout)).get("result", {}).get("targetInfos", [])
            remote = []
            for target in targets:
                if target.get("type") != "iframe":
                    continue
                if "parentFrameId" not in target:
                    return _fail("the browser does not name the parent frame of its out-of-process frames")
                origin = _origin_of(str(target.get("url") or ""))
                if target["parentFrameId"] in walked and origin in wanted and target.get("targetId"):
                    remote.append((target["targetId"], target["parentFrameId"], origin))
            found: list[ChildFrame] = []
            attached: list[str] = []
            worlds: dict[str, int] = {}

            async def world(frame_id: str, on: str) -> Optional[int]:
                if (on, frame_id) not in worlds:
                    made = await self._cdp("Page.createIsolatedWorld", {"frameId": frame_id, "worldName": _VAULT_WORLD},
                                           session_id=on, timeout=timeout)
                    context = made.get("result", {}).get("executionContextId")
                    worlds[(on, frame_id)] = context if isinstance(context, int) and not isinstance(context, bool) else 0
                return worlds[(on, frame_id)] or None

            try:
                for fid, origin in local[:CHILD_FRAMES_MAX]:
                    context, owner = await world(fid, session_id), await world(nodes[fid][0], session_id)
                    if context and owner:
                        found.append(ChildFrame(fid, origin, session_id, document, context_id=context,
                                                owner_context_id=owner))
                for tid, parent, origin in remote[:max(0, CHILD_FRAMES_MAX - len(found))]:
                    self._frame_attach_pending.add(tid)
                    try:
                        attach = await self._cdp("Target.attachToTarget", {"targetId": tid, "flatten": True},
                                                 timeout=timeout)
                        sid = attach["result"]["sessionId"]
                        attached.append(sid)
                        with self._state_lock:
                            self._vault_frame_sessions.add(sid)
                    finally:
                        self._frame_attach_pending.discard(tid)
                    # Page events on this session count the frame's documents (``_frame_navs``).
                    await self._cdp("Page.enable", session_id=sid, timeout=timeout)
                    own = (await self._cdp("Page.getFrameTree", session_id=sid, timeout=timeout)
                           ).get("result", {}).get("frameTree") or {}
                    # The frame the session holds must be the target that was attributed to the page: its
                    # navigations are counted under that id.
                    context = await world(tid, sid) if (own.get("frame") or {}).get("id") == tid else None
                    owner = await world(parent, session_id)
                    if context and owner:
                        found.append(ChildFrame(tid, origin, session_id, document, context_id=context,
                                                owner_context_id=owner, session_id=sid))
            except BaseException:
                await self._detach_sessions(attached, timeout=timeout)
                raise
            unused = [sid for sid in attached if sid not in {f.session_id for f in found}]
            await self._detach_sessions(unused, timeout=timeout)
            with self._state_lock:
                if self._page_session_id != session_id or self._documents.get(session_id, 0) != document:
                    moved = True
                else:
                    moved = False
                    for frame in found:
                        self._child_frames[(session_id, frame.frame_id)] = frame
            if moved:
                await self._detach_sessions([f.session_id for f in found if f.session_id], timeout=timeout)
                return _fail(_SESSION_CHANGED, code="session_changed")
            return {"ok": True, "frames": [{"frame_id": f.frame_id, "origin": f.origin, "oopif": f.session_id is not None}
                                           for f in found]}

        try:
            # release + tree + targets, then per frame at most attach, enable, its tree and two worlds, and
            # the detaches of a failed lookup: each call bounded by ``timeout``.
            return _schedule(_find(), loop, timeout=timeout * (3 + 7 * CHILD_FRAMES_MAX) + 1)
        except Exception as exc:  # health: allow BLE001 -- the caller fills no frame on any failure
            return _err(exc)

    def release_child_frames(self, session_id: str, *, timeout: float = 5.0) -> None:
        """Drop the frames ``child_frames`` registered for ``session_id`` and detach the sessions it
        attached to them. Best effort; never raises."""
        from browser.supervisor import _schedule

        loop = self._loop
        if loop is None or not loop.is_running():
            with self._state_lock:
                for key in [k for k in self._child_frames if k[0] == session_id]:
                    self._child_frames.pop(key, None)
            return
        try:
            _schedule(self._release_child_frames(session_id, timeout=timeout), loop, timeout=timeout * 2 + 1)
        except Exception as exc:  # health: allow BLE001 -- a failed detach leaves an idle session, nothing more
            logger.debug("vault frames: release failed (%s)", type(exc).__name__)

    async def _release_child_frames(self, session_id: str, *, timeout: float) -> None:
        with self._state_lock:
            frames = [self._child_frames.pop(k) for k in [k for k in self._child_frames if k[0] == session_id]]
        await self._detach_sessions([f.session_id for f in frames if f.session_id], timeout=timeout)

    async def _detach_sessions(self, sessions: list[str], *, timeout: float) -> None:
        for sid in sessions:
            try:
                await self._cdp("Target.detachFromTarget", {"sessionId": sid}, timeout=timeout)
            except Exception:  # health: allow BLE001 -- the frame may be gone already
                pass
            finally:
                with self._state_lock:
                    self._vault_frame_sessions.discard(sid)

    # ── pinned calls ──────────────────────────────────────────────────────────

    def _live_child_frame(self, session_id: str, frame_id: str) -> tuple[Optional[ChildFrame], Optional[dict[str, Any]]]:
        """The registered frame, or the refusal: the supervisor left the page session, the page
        committed another document, or the frame was never registered on this session."""
        from browser.supervisor import _SESSION_CHANGED, _fail

        with self._state_lock:
            if not self._active or not session_id or self._page_session_id != session_id:
                return None, _fail(_SESSION_CHANGED, code="session_changed")
            frame = self._child_frames.get((session_id, frame_id))
            if frame is None:
                return None, _fail("the frame is not a registered child frame of this page", code="frame_unknown")
            if self._documents.get(session_id, 0) != frame.page_document:
                return None, _fail("the page navigated since its frames were found", code="document_changed")
        return frame, None

    def _frame_document(self, frame_id: str) -> int:
        with self._state_lock:
            return self._frame_navs.get(frame_id, 0)

    def evaluate_frame(self, expression: str, *, session_id: str, frame_id: str,
                       timeout: float = 10.0) -> dict[str, Any]:
        """Evaluate ``expression`` in the registered child frame ``frame_id`` of page session
        ``session_id`` (never awaiting a promise; by value). Returns ``{"ok": True, "result",
        "result_type", "document"}`` (``document`` = the frame's document count the script was sent
        under, for ``insert_text_frame``) or ``{"ok": False, "error", "code"?}``. Never raises."""
        from browser.supervisor import _err, _fail, _schedule

        loop = self._loop
        if loop is None or not loop.is_running():
            return _fail("supervisor loop is not running")
        _frame, refusal = self._live_child_frame(session_id, frame_id)
        if refusal is not None:
            return refusal

        async def _eval() -> tuple[Optional[dict[str, Any]], Any, int]:
            frame, refused = self._live_child_frame(session_id, frame_id)  # re-checked on the loop
            if refused is not None:
                return refused, None, 0
            document = self._frame_document(frame_id)
            # In the vault's isolated world of the frame: a navigation destroys it, so a script can never
            # run in a document that replaced the registered one.
            params: dict[str, Any] = {"expression": expression, "returnByValue": True, "awaitPromise": False,
                                      "userGesture": True, "contextId": frame.context_id}
            reply = await self._cdp("Runtime.evaluate", params, session_id=frame.session_id or session_id, timeout=timeout)
            return None, reply, document

        try:
            refused, reply, document = _schedule(_eval(), loop, timeout=timeout + 1)
        except Exception as exc:  # health: allow BLE001 -- reported, never raised into a fill
            return _err(exc)
        if refused is not None:
            return refused
        out = runtime_value(reply)
        if out.get("ok"):
            out["document"] = document
        return out

    def frame_subframes(self, *, session_id: str, frame_id: str, timeout: float = 5.0) -> dict[str, Any]:
        """How many frames the BROWSER lists inside the registered child frame (any depth, any
        process). The vault types into a frame only when this is 0: a frame inside it could take the
        focus between the focus check and the keystroke. ``{"ok": True, "count"}`` or a failure."""
        from browser.supervisor import _err, _fail, _schedule

        loop = self._loop
        if loop is None or not loop.is_running():
            return _fail("supervisor loop is not running")
        _frame, refusal = self._live_child_frame(session_id, frame_id)
        if refusal is not None:
            return refusal

        async def _count() -> dict[str, Any]:
            frame, refused = self._live_child_frame(session_id, frame_id)
            if refused is not None:
                return refused
            tree = (await self._cdp("Page.getFrameTree", session_id=frame.session_id or session_id, timeout=timeout)
                    ).get("result", {}).get("frameTree") or {}
            nodes = _tree_nodes(tree)
            # An OOPIF's own tree is rooted at it (Chrome names that root by the target id); a frame in
            # the page's process is a subtree of the page's tree.
            anchor = frame_id if frame_id in nodes else ((tree.get("frame") or {}).get("id") if frame.session_id else None)
            if not anchor:
                return _fail("the frame is not in the page's frame tree")
            inside, grew = {anchor}, True
            while grew:
                grew = False
                for fid, (parent, _origin) in nodes.items():
                    if fid not in inside and parent in inside:
                        inside.add(fid)
                        grew = True
            count = len(inside) - 1
            inside.add(frame_id)
            targets = (await self._cdp("Target.getTargets", timeout=timeout)).get("result", {}).get("targetInfos", [])
            for target in targets:
                if target.get("type") != "iframe":
                    continue
                if "parentFrameId" not in target:
                    return _fail("the browser does not name the parent frame of its out-of-process frames")
                if target["parentFrameId"] in inside:
                    count += 1
            return {"ok": True, "count": count}

        try:
            return _schedule(_count(), loop, timeout=timeout * 2 + 1)
        except Exception as exc:  # health: allow BLE001 -- the caller fails closed on any failure
            return _err(exc)

    def insert_text_frame(self, text: str, *, session_id: str, frame_id: str, document: int, page_origin: str,
                          timeout: float = 5.0) -> dict[str, Any]:
        """Type ``text`` as TRUSTED input into the focused element of the registered child frame.

        Like ``insert_text`` this does not know which element holds focus: the caller asserts it inside
        the frame first (its focus script, sent through ``evaluate_frame``, whose ``document`` it passes
        here). Immediately before the keystroke, on the supervisor loop, this checks that the page
        session and its document are the ones the frame was found on, that the frame still holds that
        document, and that the TOP page is on ``page_origin`` with its focus on this frame's owner
        element: a keystroke sent while another frame of the page holds the focus would land there. An
        OOPIF gets the keystroke on its own session, a frame in the page's process on the page session
        (the browser types into the focused frame).

        Returns ``{"ok": True}`` or ``{"ok": False, "error", "code"}`` with ``session_changed`` /
        ``document_changed`` / ``frame_unknown`` / ``origin_changed`` / ``frame_not_focused``. Never raises.
        """
        from browser.supervisor import _err, _fail, _schedule

        loop = self._loop
        if loop is None or not loop.is_running():
            return _fail("supervisor loop is not running")
        _frame, refusal = self._live_child_frame(session_id, frame_id)
        if refusal is not None:
            return refusal

        def _still(frame_doc: int) -> tuple[Optional[ChildFrame], Optional[dict[str, Any]]]:
            frame, refused = self._live_child_frame(session_id, frame_id)
            if refused is None and self._frame_document(frame_id) != frame_doc:
                return None, _fail("the frame navigated since it was checked", code="document_changed")
            return frame, refused

        async def _type() -> dict[str, Any]:
            frame, refused = _still(document)
            if refused is not None:
                return refused
            owner = await self._cdp("DOM.getFrameOwner", {"frameId": frame_id}, session_id=session_id, timeout=timeout)
            backend_node = owner.get("result", {}).get("backendNodeId")
            if not backend_node:
                return _fail("the frame has no owner element on the page", code="frame_not_focused")
            # Resolved in the vault's world of the frame's parent: the check reads focus through prototypes
            # the page's own scripts cannot patch.
            node = await self._cdp("DOM.resolveNode", {"backendNodeId": backend_node,
                                                       "executionContextId": frame.owner_context_id},
                                   session_id=session_id, timeout=timeout)
            object_id = node.get("result", {}).get("object", {}).get("objectId")
            if not object_id:
                return _fail("the frame has no owner element on the page", code="frame_not_focused")
            try:
                checked = runtime_value(await self._cdp(
                    "Runtime.callFunctionOn",
                    {"objectId": object_id, "returnByValue": True, "awaitPromise": False,
                     "functionDeclaration": _OWNER_FOCUSED_JS.replace("__ORIGIN__", json.dumps(page_origin))},
                    session_id=session_id, timeout=timeout))
            finally:
                try:
                    await self._cdp("Runtime.releaseObject", {"objectId": object_id}, session_id=session_id,
                                    timeout=timeout)
                except Exception:  # health: allow BLE001 -- a leaked handle is released with the document
                    pass
            verdict = checked.get("result") if checked.get("ok") else None
            if isinstance(verdict, dict) and verdict.get("refused") == "origin_changed":
                return _fail("the page left the bound origin", code="origin_changed")
            if not (isinstance(verdict, dict) and verdict.get("focused") is True):
                return _fail("the page's focus is not on the frame", code="frame_not_focused")
            frame, refused = _still(document)  # the awaits above let events in: check once more
            if refused is not None:
                return refused
            reply = await self._cdp("Input.insertText", {"text": text}, session_id=frame.session_id or session_id,
                                    timeout=timeout)
            if isinstance(reply, dict) and reply.get("error"):
                return _fail(f"Input.insertText failed: {reply['error']}")
            return {"ok": True}

        try:
            return _schedule(_type(), loop, timeout=timeout * 5 + 1)
        except Exception as exc:  # health: allow BLE001 -- trusted typing must report failure, never raise into a fill
            return _err(exc)
