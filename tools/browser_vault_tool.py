#!/usr/bin/env python3
"""Vault-backed model-blind browser autofill tools.

One model-facing tool, ``browser_vault``, deferred behind tool_search (only its catalog line is
paid per request) and available wherever a browser is. Its actions:

- ``list``  → handles + metadata (for logins this includes the
  identifier — it is NOT a secret; ``fill`` types it with the password). Passwords are
  never returned.
- ``fill``  → server-side fill of the CURRENT page from a vault
  handle: the password field for logins, card fields for payment items (after
  the user confirms), address fields for address items. The secret is
  resolved locally, the page origin must EXACTLY match the item's bound
  origin (pre-checked AND re-asserted synchronously inside the fill script),
  the field is chosen by the ported login-control classifier, injection runs
  exclusively over the supervisor CDP WebSocket (never argv) — or, for a plugin browser with no CDP
  endpoint, through its registered ``BrowserBackend`` (Camofox's REST evaluate) — and the tool
  result reports only ``{filled_fields, kind, origin, success}`` (a login also says whether its
  identifier was filled, ``identifier_filled``) — the
  password never appears in tool results, logs, or the session DB, and its
  exact bytes are registered with the browser-result redaction boundary so
  no later browser tool call can echo them back to the model.
- ``enter_code`` → a one-time code for the current page: minted from a saved
  login's authenticator key (same origin binding as ``fill``, checked before
  the code is generated) or typed by the user into their surface's prompt.
  The code box may sit in a cross-origin frame the page's origin vouches for
  (``CODE_FRAME_ORIGINS``: Google Payments inside a Google page); the form's
  own Verify button is pressed only after the user agrees.

Ported design from Merit-Systems/OpenInstinct (MIT): opaque-handle vault
autofill (kernel-login-autofill.ts / fill_from_vault.ts).
"""

from __future__ import annotations

import itertools
import json
import re
import subprocess
import secrets
import logging
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Generator, Optional

from agent.browser_page_backend import BrowserBackend, PageValue, is_page_value
from agent.vault_store import normalize_origin
from tools.browser_vault_context import plugin_errors_as_refusal, saved_origins, snapshot_refusal, write_backend_code

if TYPE_CHECKING:
    from browser.supervisor import CDPSupervisor

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Availability check
# ---------------------------------------------------------------------------

def _check_vault_available() -> bool:
    """Schema-gate: the vault rides with the browser. An empty vault still needs save_login so the
    agent can offer to remember a login the first time it meets a form; hiding the tool until an item
    exists meant nobody ever discovered the feature. Deferral keeps that presence nearly free."""
    from agent.browser_page_registry import list_providers  # ty: ignore[missing-module-member]  # dynamically exported by ProviderRegistry.export(globals())
    from browser.session_cdp import get_cdp_override_raw
    from tools.browser_use_cli import browser_exec_available
    return bool(browser_exec_available() or get_cdp_override_raw() or list_providers())


# ---------------------------------------------------------------------------
# JS evaluation plumbing (server-side; results never carry secret values)
# ---------------------------------------------------------------------------

# A secret-bearing script runs inside this wrapper on a page backend, so a page exception is answered
# in-page and its message (which may quote the script) never reaches the backend's error path or logs.
_PAGE_FILL_FAILED = {"hermes_vault_eval_failed": True}
# Null-prototype like every vault verdict (see ``agent.vault_login_classifier._ORIGIN_GUARD_JS``).
_PAGE_FILL_FAILED_JS = "{ __proto__: null, hermes_vault_eval_failed: true }"

# Read-back pacing. A framework commits on its own schedule, so one read is a guess: 500 ms (~30
# frames) is where a real commit has happened or is not coming. Polling beats a single sleep because a
# mask or a late revert can write the value twice.
# The read-back is a sample, so a revert shorter than the gap between two samples is not seen. 10 ms
# is under one frame; on a remote browser the CDP round trip is the real gap. A watcher inside the page
# would not close it: an input listener never fires on a programmatic revert, MutationObserver does not
# see the value property, a value-setter hook fights React's own tracker on that property, and a script
# that waits needs a backend that awaits promises (a plugin page backend's evaluate does not promise
# to) and a page whose timers run (a background tab's run about once a second). So every vault script
# answers synchronously, and the supervisor runs them without ``awaitPromise``: an awaited result is
# resolved through the page's own ``then``, which a page can define on ``Object.prototype``.
_FILL_VERIFY_INTERVAL_S = 0.01
_FILL_VERIFY_CEILING_S = 0.5
# A value counts as kept only once every field has read back right for this long without a miss:
# a framework can show the value for a frame and revert it on its next commit.
_FILL_VERIFY_STABLE_S = 0.2

@dataclass(frozen=True)
class _Pin:
    """The page channel a running vault operation checked its origin on: the plugin page backend
    (``page``), or the CDP supervisor (``page`` None) on page session ``session``."""

    page: Optional[BrowserBackend]
    session: Optional[str]


# The channel the running fill or enter_code validated. Every script of it goes there: the
# inspection, the write, each focus check, the read-back that carries the expected values, and the
# cleanup. The supervisor refuses a session it has moved off (focus_page, a reconnect), and
# ``_eval_channel`` refuses once ``_page_backend`` names another channel, so no script runs on a page
# the operation never inspected. None = no operation is running.
_fill_pin: ContextVar[Optional[_Pin]] = ContextVar("vault_fill_pin", default=None)

_MOVED = {"success": False, "error_type": "supervisor_required",
          "error": "The browser moved to another tab or is reconnecting since the page origin was checked. "
                   "Nothing was written; retry in a moment."}
# The same move refused at a keystroke: by then the JS write (the password) and any earlier keys are on
# the page the origin check passed, so only what is left is withheld.
_MOVED_WHILE_TYPING = ("The browser moved to another tab or is reconnecting since the page origin was checked. "
                       "Nothing further was typed; retry in a moment.")

# Origins of payment processors that host card fields in their own cross-origin frame on the merchant's
# page (the bound origin): Stripe Elements. A payment item bound to the merchant also fills such a frame,
# and a frame on another of the item's own saved origins (Google Ads billing embeds the add-card form of
# payments.google.com), but only one that hangs directly from the bound page
# (``CDPSupervisor.child_frames``); every script there asserts the frame's own origin in-page, and every
# write first checks that the page embedding it is still on the bound origin. Logins never look at frames.
HOSTED_CARD_FIELD_ORIGINS = ("https://js.stripe.com",)

# Which cross-origin frames a one-time code may be typed into, keyed on the TOP page's origin: a rule is a
# pattern the whole normalized top origin must match (https, no port) and the exact frame origins it vouches
# for. Google's own pages (ads.google.com Admin > Advertiser verification, pay.google.com, ...) embed the
# "Confirm your payment method" code form of Google Payments, whose 6-digit code comes from the temporary
# charge on the card statement. ``enter_code`` looks for a code box in the top page (and its same-origin
# frames) first; only when there is none does it look into a frame on one of these origins that hangs
# directly from the page (``CDPSupervisor.child_frames``), and a saved login's code also goes into a frame on
# another of that login's own saved origins. A frame on any other origin is never inspected or typed into,
# whatever the page embeds, and every script sent to the frame re-asserts the frame's origin in-page while
# every write first checks that the top page is still on the origin the code was asked for.
CODE_FRAME_ORIGINS: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (re.compile(r"https://(?:[a-z0-9-]+\.)*google\.com"), ("https://payments.google.com",)),
)


def code_frame_origins(top_origin: str, meta: Any = None) -> tuple[str, ...]:
    """The frame origins a one-time code may be typed into on a top page at ``top_origin``: the
    ``CODE_FRAME_ORIGINS`` rules that match it, plus a saved login's other saved origins. Never the top
    origin itself (its same-origin frames are part of the page) and nothing for any other top page."""
    origins = [o for pattern, allowed in CODE_FRAME_ORIGINS if pattern.fullmatch(top_origin) for o in allowed]
    if meta is not None and getattr(meta, "kind", None) == "login":
        origins += saved_origins(meta)
    return tuple(o for o in dict.fromkeys(origins) if o != top_origin)


@dataclass(frozen=True)
class _FrameCtx:
    """A cross-origin card frame of the pinned page: its frame id (as the supervisor registered it), its
    own origin (asserted inside every script sent there) and the bound origin of the page embedding it."""

    frame_id: str
    origin: str
    page_origin: str


# Inside ``_in_frame``: every script of the fill goes to this frame of the pinned page session, not to the page.
_frame_ctx: ContextVar[Optional[_FrameCtx]] = ContextVar("vault_frame_ctx", default=None)


@contextmanager
def _in_frame(frame: Optional[_FrameCtx]) -> Iterator[None]:
    token = _frame_ctx.set(frame)
    try:
        yield
    finally:
        _frame_ctx.reset(token)


def _frame_guarded(expression: str, origin: str) -> str:
    """``expression`` behind the frame's own origin check: on a frame that navigated to another origin
    it returns a refusal before ``expression`` (which may carry a value) is evaluated at all."""
    return ("(() => { \"use strict\"; if (window.location.origin !== " + json.dumps(origin) + ") "
            "return { __proto__: null, refused: \"origin_changed\", found: window.location.origin }; "
            "return (" + expression + "); })()")


# Per-key pacing for a masked field. A mask processes keystrokes as they arrive, so a value typed
# one character at a time (60 ms apart, roughly a fast human) survives where a bulk insert loses
# characters. Only used after a bulk insert read back as a mismatch.
_TYPE_PER_KEY_DELAY_S = 0.06


def _page_backend(task_id: str) -> Optional[BrowserBackend]:
    """The page this operation runs on when it is not the task's CDP session: the Desktop in-app browser
    page pinned for a ``target='preview'`` operation, else the plugin browser holding this task's live page
    (e.g. Camofox), else None."""
    from agent.browser_page_registry import backend_for_task
    from tools.browser_vault_preview import active_page
    return active_page() or backend_for_task(task_id)


def _page_eval(backend: BrowserBackend, task_id: str, expression: str, *, secret: bool) -> dict[str, PageValue]:
    """Evaluate on a plugin page backend. On the secret path every failure gets fixed text."""
    if secret:
        expression = ("(() => { try { return (" + expression + "); } catch (_) { return "
                      + _PAGE_FILL_FAILED_JS + "; } })()")
    try:
        result = backend.evaluate(task_id, expression, secret=secret)
        if not is_page_value(result):
            raise ValueError("Expected JSON data from the browser")
    except Exception as exc:  # health: allow BLE001 -- plugin failure becomes a typed refusal
        detail = "" if secret else f": {str(exc)[:200]}"
        return {"success": False, "error_type": "eval_failed",
                "error": f"The {backend.name} browser could not run the vault script{detail}"}
    if secret and _parse_json_result(result) == _PAGE_FILL_FAILED:
        return {"success": False, "error_type": "eval_failed",
                "error": f"The {backend.name} browser could not run the vault script"}
    return {"success": True, "result": result}


@dataclass(frozen=True)
class _CheckedPage:
    """A page origin and the channel it was checked on: the plugin page backend (``page``), or the
    CDP page session (``session``). ``session`` is None when there is no session to check: a plugin
    page backend owns its page, and without a supervisor there is no CDP."""

    origin: str
    session: Optional[str] = None
    page: Optional[BrowserBackend] = None


def _holds_checked_session(task_id: str, checked: Optional[str]) -> bool:
    """True when the CDP side still holds ``checked``: the supervisor is on that session, or there is
    neither a supervisor nor a checked session (nothing to move)."""
    supervisor = _ensure_supervisor(task_id)
    if supervisor is None:
        return checked is None
    return checked is not None and supervisor.current_page_session() == checked


@contextmanager
def _stamps_removed(task_id: str, nonce: str) -> Generator[None, None, None]:
    """Remove the stamps of the inspection ``nonce`` on every exit of the operation that made them.

    Each operation stamps under its own attribute name, so nothing else ever removes them, and a
    stamp left behind lets a later read address the control the vault targeted. Runs inside the
    pinned block, on the channel the operation checked; a failed or refused removal leaves the
    result as is. After a channel move the removal is refused by design (sending it to the new
    channel would act on a page the operation never inspected), so the old page keeps its stamps.
    It still runs while a human holds the Bot Desktop screen (see ``_fenced_page_op``).
    """
    from agent.vault_login_classifier import build_unstamp_js
    try:
        yield
    finally:
        _eval_js(task_id, build_unstamp_js(nonce))


@contextmanager
def _pinned_page_session(task_id: str, checked: _CheckedPage) -> Generator[Optional[dict[str, Any]], None, None]:
    """Pin every eval inside this block to the channel the origin check ran on.

    The pin is that plugin page or CDP session, not the one current when the block is entered: a
    reconnect or a ``focus_page`` in between (a payment prompt can last minutes) moves the
    supervisor to a tab the origin check never looked at, and a plugin page that closed or opened
    moves the operation between the plugin and CDP. ``_eval_channel`` holds every script inside the
    block to the same channel, because ``enter_code`` waits for the user while inside it.
    Yields the refusal to return when the channel is no longer the checked one (the supervisor moved,
    is reconnecting or is gone, a plugin page came or went), or when there was a supervisor but no
    session to check.
    """
    page = _page_backend(task_id)
    moved = page is not checked.page or (page is None and not _holds_checked_session(task_id, checked.session))
    token = _fill_pin.set(_Pin(checked.page, checked.session))
    try:
        yield dict(_MOVED) if moved else None
    finally:
        _fill_pin.reset(token)


def _eval_channel(task_id: str) -> tuple[BrowserBackend | None, str | None, dict[str, PageValue] | None]:
    """``(page backend or None for CDP, CDP session to pin, refusal)`` for the next script. Inside a
    pinned block the channel is the checked one; a channel that changed since is refused, so a
    script is never re-routed between the plugin page and the supervisor mid-operation."""
    page = _page_backend(task_id)
    pin = _fill_pin.get()
    if pin is None:
        return page, None, None
    if page is not pin.page:
        return None, None, dict(_MOVED)
    if page is None and pin.session is None and _ensure_supervisor(task_id) is not None:
        # Checked with no CDP session (no supervisor then, or one mid-reconnect): a script sent with no
        # session would run on whatever tab a supervisor attached since holds.
        return None, None, dict(_MOVED)
    return page, pin.session, None


def _eval_js(task_id: str, expression: str) -> dict[str, Any]:
    """Evaluate NON-SECRET JS on the current page (inspection, origin reads): on the plugin browser
    holding the task's page, else over the task's CDP supervisor. Without either the call reports it."""
    page, session, refusal = _eval_channel(task_id)
    if refusal is not None:
        return refusal
    if _frame_ctx.get() is not None:
        return _frame_eval(task_id, page, session, expression, secret=False)
    if page is not None:
        return _page_eval(page, task_id, expression, secret=False)
    supervisor = _ensure_supervisor(task_id)
    if supervisor is None:
        return {"success": False, "error": "no supervised browser session for this task; open the page with "
                                           "browser_exec first"}
    sup = supervisor.evaluate_runtime(expression, session_id=session, await_promise=False)
    if sup.get("ok"):
        return {"success": True, "result": sup.get("result")}
    out = {"success": False, "error": str(sup.get("error") or "evaluate failed")}
    if sup.get("code") == "session_changed":  # the supervisor moved off the checked page session
        out["error_type"] = "supervisor_required"
    return out


def _ensure_supervisor(task_id: str):
    """The supervisor for ``task_id`` (browser_exec attaches one on every call), attaching one on demand to
    the task's session CDP endpoint when none is running. None when no endpoint is known; a fill then
    refuses rather than touching argv."""
    from browser.supervisor import SUPERVISOR_REGISTRY

    supervisor = SUPERVISOR_REGISTRY.get(task_id)
    if supervisor is not None:
        return supervisor
    from browser.session import session_for_task
    from browser.session_cdp import get_dialog_policy_config, resolve_cdp_override

    cdp_url = str(session_for_task(task_id).get("cdp_url") or "")
    if not cdp_url:
        return None
    policy, timeout_s = get_dialog_policy_config()
    try:
        return SUPERVISOR_REGISTRY.get_or_start(task_id=task_id, cdp_url=resolve_cdp_override(cdp_url),
                                                dialog_policy=policy, dialog_timeout_s=timeout_s)
    except Exception as exc:  # health: allow BLE001 -- a failed attach is reported as supervisor_required
        logger.debug("vault fill: supervisor attach to the task's session failed (%s)", exc)
        return None


def _eval_js_secret(task_id: str, expression: str) -> dict[str, Any]:
    """Evaluate a SECRET-BEARING JS expression. Supervisor CDP-WS only.

    Fails closed: there is deliberately NO subprocess path, because that would
    place the expression — and therefore the credential bytes — in argv,
    visible to any process listing. When no supervisor session is available
    the caller gets a typed refusal (``error_type='supervisor_required'``) and
    nothing is written. A plugin browser holding the task's page (no CDP endpoint) carries the
    expression over its own transport instead; see ``agent.browser_page_backend``.
    Inside a pinned block the script goes only to the checked channel (``_eval_channel``).
    """
    page, session, refusal = _eval_channel(task_id)
    if refusal is not None:
        return refusal
    supervisor = None
    if page is None:
        try:
            supervisor = _ensure_supervisor(task_id)
        except Exception as exc:
            logger.debug("vault fill: supervisor unavailable (%s)", exc)

    if page is None and supervisor is None:
        return {
            "success": False,
            "error_type": "supervisor_required",
            "error": (
                "Vault fill requires the supervised browser session (direct "
                "CDP WebSocket), and this task has none. Open the page with "
                "browser_exec and retry."
            ),
        }

    taken = _human_lease_refusal(task_id)
    if taken is not None:
        return taken

    if _frame_ctx.get() is not None:
        return _frame_eval(task_id, page, session, expression, secret=True)
    if page is not None:
        return _page_eval(page, task_id, expression, secret=True)
    assert supervisor is not None
    try:
        sup = supervisor.evaluate_runtime(expression, session_id=session, await_promise=False)
    except Exception as exc:  # health: allow BLE001 -- its text can quote the expression, i.e. the secret
        logger.debug("vault fill: secret-bearing evaluate raised %s", type(exc).__name__)
        return {"success": False, "error_type": "eval_failed",
                "error": "The browser could not run the vault script."}
    if sup.get("ok"):
        return {"success": True, "result": sup.get("result"), "document": sup.get("document")}
    return {
        "success": False,
        "error_type": "supervisor_required"
        if "supervisor" in str(sup.get("error") or "").lower() or sup.get("code") == "session_changed"
        else "eval_failed",
        "error": str(sup.get("error") or "eval failed"),
    }


# A frame call refused because the page or the frame moved since the frames were found.
_FRAME_MOVED = {"success": False, "error_type": "page_navigated",
                "error": ("The page navigated since its card frame was found. Nothing further was written; retry "
                          "once the page settles.")}


def _frame_eval(task_id: str, page: Any, session: Optional[str], expression: str, *, secret: bool) -> dict[str, Any]:
    """Evaluate ``expression`` in the current card frame (``_frame_ctx``) of the pinned page session,
    behind the frame's own origin check. A SECRET script first checks that the page embedding the
    frame is still on the bound origin. Supervisor only: a plugin page backend has no frame channel."""
    frame = _frame_ctx.get()
    supervisor = None if page is not None else _ensure_supervisor(task_id)
    evaluate = getattr(supervisor, "evaluate_frame", None)
    if frame is None or not session or not callable(evaluate):
        return dict(_MOVED)
    if secret:
        moved = _embedding_page_refusal(task_id, frame)
        if moved is not None:
            return moved
    try:
        sup = evaluate(_frame_guarded(expression, frame.origin), session_id=session, frame_id=frame.frame_id)
    except Exception as exc:  # health: allow BLE001 -- its text can quote the expression, i.e. the secret
        logger.debug("vault fill: frame evaluate raised %s", type(exc).__name__)
        sup = {"ok": False, "error": "evaluate failed"}
    if sup.get("ok"):
        return {"success": True, "result": sup.get("result"), "document": sup.get("document")}
    if sup.get("code") == "session_changed":
        return dict(_MOVED)
    if sup.get("code") in ("document_changed", "frame_unknown"):
        return dict(_FRAME_MOVED)
    if secret:
        return {"success": False, "error_type": "eval_failed", "error": "The browser could not run the vault script in the card frame."}
    return {"success": False, "error": str(sup.get("error") or "evaluate failed")[:200]}


def _embedding_page_refusal(task_id: str, frame: _FrameCtx) -> Optional[dict[str, Any]]:
    """None while the pinned page (the one embedding ``frame``) is still on the bound origin, else the
    refusal. Checked in-page on the page session before every secret script sent to the frame."""
    from agent.vault_login_classifier import build_origin_check_js

    with _in_frame(None):
        res = _eval_js(task_id, build_origin_check_js(frame.page_origin))
    verdict = _parse_json_result(res.get("result")) if res.get("success") else None
    if isinstance(verdict, dict) and verdict.get("ok") is True:
        return None
    if res.get("error_type") == "supervisor_required":
        return dict(_MOVED)
    found = verdict.get("found") if isinstance(verdict, dict) else None
    return {"success": False, "error_type": "origin_changed",
            "error": (f"Refused: the page embedding the card frame left the bound origin ({frame.page_origin}) "
                      f"(now on {found or 'unknown'}). Nothing further was written.")}


def _human_lease_refusal(task_id: str) -> Optional[dict[str, Any]]:
    """The refusal for a write while a human holds the Bot Desktop screen, else None.

    Re-admit at every WRITE: the handler-level fence (_fenced_page_op) admitted before a possibly
    human-length prompt (enter_code waits for the user's code) or a run of focus checks; a takeover
    since must refuse before the credential lands in a page the human is now typing into. The outer
    epoch check only discards the result, and a fill is a side effect, not a result.
    """
    from tools.browser_vault_preview import active_page
    if active_page() is not None or not _bot_desktop_browser_session(task_id):
        return None
    from bots.desktop import lease as _bd_lease
    try:
        _bd_lease.assert_agent_may_act()
    except _bd_lease.HumanHasControl as exc:
        return {"success": False, "error_type": "human_has_control", "error": str(exc)}
    return None


def _parse_json_result(raw: Any) -> Any:
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            return raw
    return raw


def _current_page_origin(task_id: str) -> Optional[str]:
    res = _eval_js(task_id, "window.location.href")
    if not res.get("success"):
        return None
    href = str(res.get("result") or "").strip().strip('"').strip("'")
    if not href or href == "about:blank":
        return None
    try:
        from agent.vault_store import normalize_origin

        return normalize_origin(href)
    except Exception:
        return None


def _deep_probe(selector: str, *, rendered: bool = True, frames: bool = False) -> str:
    """A JS expression truthy when ``selector`` matches in the document or any open shadow root (the
    inspection and fill scripts reach shadow-root forms, so tab selection must too). With ``rendered``
    only a control the fill could use counts, by the inspection script's own visibility test: a tab
    whose password box sits in a hidden container (an earlier step of the flow) is not a login tab.
    With ``frames`` the documents of same-origin child frames count too, as the checkout fill walks
    them (Google Payments renders its card form in one)."""
    shown = ("(e) => { const st = getComputedStyle(e); return st.display !== 'none' && st.visibility !== 'hidden'"
             " && e.getClientRects().length !== 0; }") if rendered else "() => true"
    inner = (" || (frames && (e.tagName === 'IFRAME' || e.tagName === 'FRAME') && (() => { try { "
             "return e.contentWindow.location.origin === window.location.origin && w(e.contentDocument); } "
             "catch (_) { return false; } })())")
    return ("((s, shown, frames) => { const w = (r) => Array.from(r.querySelectorAll(s)).some(shown) || "
            "Array.from(r.querySelectorAll('*')).some((e) => (e.shadowRoot && w(e.shadowRoot))" + inner + "); "
            "return w(document); })(" + json.dumps(selector) + ", " + shown + ", " + ("true" if frames else "false") + ")")


# Per kind: a JS probe that is truthy on a tab holding the form this kind fills.
_TAB_PROBES = {
    "login": _deep_probe("input[type=password]"),
    "payment": _deep_probe("input[autocomplete^=cc-], [name*=card i], [placeholder*=card i], [name*=cvc i], [name*=cvv i]",
                           frames=True),
    "address": _deep_probe("input[autocomplete^=address-], [autocomplete=postal-code], [name*=address i], [name*=zip i], [name*=postal i]",
                           frames=True),
}
# Input.insertText types into whatever holds focus, and a frame on the page (another origin, its own
# process) can take focus between the focus check and the keystroke. Such a page gets the JS write,
# which addresses the stamped control itself; the focus check refuses a frame that appears later. For a
# login a hidden frame counts too: refusing the keystroke there costs nothing. (A card has its own rule,
# ``_FOREIGN_FRAME_PROBE``.)
_FRAME_PROBE = _deep_probe("iframe, frame, object, embed", rendered=False)
# A card is typed (Input.insertText) so the site's own validators register it: Google Payments keeps a
# value set by script out of its form. Its card form sits in a same-origin child frame, and the page
# always holds hidden frames of other Google origins, so the login rule (no frame at all) would never
# let a card be typed there. A card is typed unless a frame that could take the focus is on the page:
# one the fill cannot see into (another origin, an <object> or <embed>) that is rendered. Same-origin
# frames are searched the same way, and a frame with no box (display: none) cannot hold focus. The
# focus check before every key (``build_focus_js(frames=True)``) applies the same rule.
# The probe also counts the <iframe> and <frame> elements it saw, for ``_card_frames_clear`` to compare
# with the browser's own listing: a frame inside a closed shadow root is invisible to every page script.
# Only those two count: an <object> or <embed> holds a frame only for some content, so counting one
# would let a frame hidden elsewhere pass on its place (a rendered one is ``risky`` anyway, and a hidden
# one that holds a frame is listed without being counted, which refuses).
_FOREIGN_FRAME_PROBE = (
    "(() => { const tags = ['IFRAME', 'FRAME', 'OBJECT', 'EMBED', 'FENCEDFRAME']; let seen = 0, shown = 0, risky = false; "
    "const same = (e) => { if (e.tagName !== 'IFRAME' && e.tagName !== 'FRAME') return null; try { "
    "return e.contentWindow.location.origin === window.location.origin ? e.contentDocument : null; } "
    "catch (_) { return null; } }; "
    "const w = (r) => { for (const e of r.querySelectorAll('*')) { if (e.shadowRoot) w(e.shadowRoot); "
    "if (!tags.includes(e.tagName)) continue; if (e.tagName === 'IFRAME' || e.tagName === 'FRAME') seen += 1; "
    "const inner = same(e); const box = e.getClientRects().length !== 0; if (box) shown += 1; "
    "if (inner) w(inner); else if (box) risky = true; } }; "
    "w(document); return { __proto__: null, risky, seen, shown }; })()")


def _card_frames_clear(task_id: str, page_origin: str, *, hidden_frames_ok: bool = False) -> bool:
    """True when a card may be typed on the pinned page: no rendered frame the page scripts cannot see
    into, and no frame the scripts cannot see at all.

    The second half is the browser's word, not the page's: a frame inside a closed shadow root is out
    of every page script's sight but in the browser's listing (``CDPSupervisor.page_frames``). The
    frames the browser lists under the top frame or under a same-origin frame of the bound origin (the
    parts of the page the scripts walk) must be exactly as many as the <iframe>/<frame> elements the
    probe counted. Neither side names the other's frames, so any difference is a no: more listed means
    a frame hides from the scripts, and a counted element the browser does not list could otherwise
    stand in for one that hides. Any doubt (no supervisor, no listing, an unreadable answer) is a no
    too: the card then goes by the in-page write, which no frame can race.
    """
    pin = _fill_pin.get()
    session = pin.session if pin is not None else None
    supervisor = _ensure_supervisor(task_id)
    frame = _frame_ctx.get()
    if frame is not None:
        return _card_frame_typing_clear(task_id, supervisor, session, frame, hidden_frames_ok=hidden_frames_ok)
    listing = getattr(supervisor, "page_frames", None)
    if not session or not callable(listing):
        return False
    probe = _parse_json_result(_eval_js(task_id, _FOREIGN_FRAME_PROBE).get("result"))
    if not isinstance(probe, dict) or probe.get("risky") is not False or not isinstance(probe.get("seen"), int):
        return False
    listed = listing(session)
    if not listed.get("ok") or not listed.get("main"):
        return False
    frames = [f for f in listed.get("frames") or [] if isinstance(f, dict)]

    def same_origin(f: dict[str, Any]) -> bool:
        try:
            return normalize_origin(str(f.get("origin") or "")) == page_origin
        except Exception:  # health: allow BLE001 -- an opaque or empty origin is not the bound one
            return False

    walked, grew = {listed["main"]}, True
    while grew:  # the scripts walk same-origin frames of the bound origin under a walked frame
        grew = False
        for f in frames:
            if f.get("id") not in walked and not f.get("oopif") and f.get("parent") in walked and same_origin(f):
                walked.add(f["id"])
                grew = True
    expected = sum(1 for f in frames if f.get("parent") in walked)
    return expected == probe["seen"]


def _card_frame_typing_clear(task_id: str, supervisor: Any, session: Optional[str], frame: _FrameCtx, *,
                             hidden_frames_ok: bool = False) -> bool:
    """True when a card may be typed into the card frame ``frame``: it holds no frame of its own, as
    its scripts see it (no <iframe>/<frame>, no rendered <object>/<embed>) and as the browser lists it.
    Any frame inside it could take the focus between the focus check and the keystroke; such a card
    frame gets the in-page write instead. Any doubt is a no.

    ``hidden_frames_ok`` (a one-time code's verification frame, which like Google Payments' carries hidden
    helper frames of its own): frames inside it are allowed when none is rendered, of any origin (a frame
    with no box cannot hold focus), and the browser lists exactly as many as its scripts counted (none
    hides from them)."""
    count = getattr(supervisor, "frame_subframes", None)
    if not session or not callable(count):
        return False
    probe = _parse_json_result(_eval_js(task_id, _FOREIGN_FRAME_PROBE).get("result"))
    seen = probe.get("seen") if isinstance(probe, dict) else None
    if not isinstance(probe, dict) or probe.get("risky") is not False or not isinstance(seen, int) \
            or isinstance(seen, bool) or (seen != 0 and not hidden_frames_ok):
        return False
    if seen != 0 and probe.get("shown") != 0:  # a rendered frame inside, even a same-origin one, can take focus
        return False
    listed = count(session_id=session, frame_id=frame.frame_id)
    return isinstance(listed, dict) and listed.get("ok") is True and listed.get("count") == seen \
        and not isinstance(listed.get("count"), bool)


def _focus_bound_origin(task_id: str, origins: str | tuple[str, ...], kind: str, *,
                        probe: Optional[str] = None) -> Optional[_CheckedPage]:
    """Point the supervisor's page session at the open tab on one of ``origins`` that holds a ``kind``
    form (browser_exec sessions open their own tabs, so the tab the supervisor attached to first is
    rarely the login page); the tab browser_exec drives wins over every other on any of them. Returns
    the focused tab's origin (``""`` matches any http(s) page) and the session ``focus_page``
    attached, else None (caller falls back to the current page).
    A plugin page backend's current page IS the tab the agent drove, so there is nothing to focus."""
    if _page_backend(task_id) is not None:
        return None
    try:
        supervisor = _ensure_supervisor(task_id)
    except Exception:
        supervisor = None
    if supervisor is None:
        return None
    focused = supervisor.focus_page(origins, accept=probe or _TAB_PROBES.get(kind))
    if not focused.get("ok"):
        return None
    if isinstance(origins, str):
        return _CheckedPage(origins or str(focused.get("url") or ""), focused.get("session_id"))
    return _CheckedPage(normalize_origin(str(focused.get("url") or "")), focused.get("session_id"))


def _current_page_check(task_id: str) -> Optional[_CheckedPage]:
    """The current page's origin, read on the channel current now (the plugin page, or the session the
    supervisor holds) and returned with it. The read is pinned to that channel, so a reconnect or a
    plugin page coming or going during the read cannot answer for another tab."""
    page = _page_backend(task_id)
    supervisor = None if page is not None else _ensure_supervisor(task_id)
    session = supervisor.current_page_session() if supervisor is not None else None
    token = _fill_pin.set(_Pin(page, session))
    try:
        origin = _current_page_origin(task_id)
    finally:
        _fill_pin.reset(token)
    return _CheckedPage(origin, session, page) if origin else None


def _unreadable_page_refusal(task_id: str, no_page_error: str) -> dict[str, Any]:
    """The refusal when no page origin could be read: why, when the browser itself is the cause.

    A browser the vault cannot reach (no CDP endpoint, e.g. a direct Browser Use Cloud session) or
    cannot read (Lightpanda, whose single page the supervisor never binds) would otherwise be told to
    open a login page that is already open. ``no_page_error`` is the text when the browser is fine, and
    when no browser is open yet (no session record): then no page is open either."""
    if _page_backend(task_id) is None:
        # health: allow PLC0415 -- browser.session loads the config module; tool registration imports this file
        from browser.session import session_for_task
        session = session_for_task(task_id)
        if (session.get("features") or {}).get("lightpanda"):
            return {"success": False, "error_type": "engine_unsupported",
                    "error": ("browser_vault cannot read or fill pages on the Lightpanda engine. Set "
                              "browser.engine to auto (Chromium) to use saved logins.")}
        if session and _ensure_supervisor(task_id) is None:
            return {"success": False, "error_type": "supervisor_required",
                    "error": ("browser_vault needs a browser it reaches over CDP, and this session's browser "
                              "exposes none (a direct Browser Use Cloud session, for example). Use the local "
                              "browser, `/browser connect`, or a browser provider with a CDP endpoint.")}
    return {"success": False, "error": no_page_error}


def _bound_page_origin(task_id: str, meta: Any, probe_kind: str, *,
                       probe: Optional[str] = None) -> _CheckedPage | dict[str, Any]:
    """The origin guard every fill of a stored secret (password, one-time code, card, address) passes
    BEFORE the backend resolves any value: the checked page (origin + the session it was checked on)
    when its origin is one of the item's saved origins, else the refusal to return. Manager items may
    bind several websites; matching is exact and nothing wildcard or parent-domain is inferred. The
    caller pins the checked session and hands the origin to ``build_fill_js``, which re-asserts it
    inside the page immediately before the write (navigation between check and fill)."""
    allowed = saved_origins(meta)
    if not allowed:
        return {"success": False, "error_type": "no_origin",
                "error": f"Vault item {meta.id!r} has no bound origin; {meta.kind} items are filled only on "
                         "the site they were saved for."}
    # One call over every saved origin, so the tab browser_exec drives wins on whichever of them it is on.
    origins = allowed[0] if len(allowed) == 1 else tuple(allowed)
    page = _focus_bound_origin(task_id, origins, probe_kind, probe=probe) or _current_page_check(task_id)
    if page is None:
        return _unreadable_page_refusal(task_id, "Could not determine the current page origin. Navigate to the login page first.")
    if page.origin not in allowed:
        return {"success": False, "error_type": "origin_mismatch",
                "error": (f"Refused: current page origin ({page.origin}) does not match the vault item's bound "
                          f"origin(s) ({', '.join(allowed)}). Vault fills only run on the exact origin(s) the "
                          "credential was saved for.")}
    return page


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------

def browser_vault_list() -> str:
    """List login handles + metadata across every enabled backend. Passwords are never included.

    A locked external manager contributes no items; instead it is reported under ``locked`` so the
    agent knows to call fill (which prompts the user to unlock) or tell the user.
    """
    from agent.vault_backends import enabled_backends
    from agent.vault_backends.unlock import can_prompt_here

    items, locked, errors = [], [], []
    for backend in enabled_backends():
        if backend.needs_unlock and not backend.is_unlocked():
            locked.append({"backend": backend.name, "display_name": backend.display_name,
                           "unlock": "browser_vault action=unlock" if can_prompt_here() else "unavailable_in_this_session"})
            continue
        try:
            metas = backend.list_items()
        except Exception as exc:
            errors.append({"backend": backend.name, "error": str(exc)[:200]})
            continue
        for meta in metas:
            entry = {"handle": meta.id, "backend": backend.name, "label": meta.label, "kind": meta.kind,
                     "origin": meta.origin, "available": meta.kind == "login" or bool(meta.origin)}
            if len(meta.allowed_origins) > 1:
                entry["allowed_origins"] = list(meta.allowed_origins)
            if meta.has_otp or backend.needs_unlock:
                entry["two_factor"] = "automatic" if meta.has_otp else "automatic if the manager stores a TOTP seed, else the user is asked"
            if meta.identifier:
                entry["identifier"] = meta.identifier
                entry["identifier_type"] = meta.identifier_type
            items.append(entry)
    out: dict[str, Any] = {"success": True, "items": items}
    if not items:
        out["hint"] = ("No saved logins. On a login page, call browser_vault action=save_login to ask the user to save one. "
                       "Never type a password yourself or ask for one in chat, even if it is shown on the page.")
    if locked:
        out["locked"] = locked
    if errors:
        out["errors"] = errors
    return json.dumps(out, ensure_ascii=False)


def _prompt_unavailable(kind: str, fallback: str) -> str:
    """No surface answered a vault prompt (no client attached, a client without the card, a timeout).
    That is not a user decline, so the agent must not be told the user declined or not to ask again."""
    return json.dumps({"success": False, "error_type": "prompt_unavailable",
                       "error": (f"No client answered the {kind} prompt (none is attached, it cannot show the card, "
                                 f"or nobody responded in time). Tell the user to {fallback}.")})


def browser_vault_unlock(backend_name: str) -> str:
    """Ask the user (via the surface's masked prompt) to unlock an external manager for this session."""
    from agent.vault_backends import enabled_backends
    # health: allow PLC0415 -- the vault store costs ~30 ms at tool discovery; only a vault call needs it
    from agent.vault_backends.unlock import VaultPromptUnavailable, can_prompt_here, get_unlock_prompt_callback

    backend = next((b for b in enabled_backends() if b.name == backend_name and b.needs_unlock), None)
    if backend is None:
        return json.dumps({"success": False, "error": f"No unlockable vault backend named {backend_name!r}."})
    if backend.is_unlocked():
        return json.dumps({"success": True, "backend": backend.name, "already_unlocked": True})
    if not can_prompt_here():
        return json.dumps({"success": False, "error_type": "unlock_unavailable",
                           "error": (f"{backend.display_name} is locked and this session cannot prompt for the "
                                     "master password (headless/cron/API). Unlock it from an interactive Hermes "
                                     "session or the Desktop app first.")})
    prompt = get_unlock_prompt_callback()
    try:
        master = prompt(backend.name, backend.display_name) if prompt else ""
    except VaultPromptUnavailable:
        return _prompt_unavailable("unlock", f"unlock {backend.display_name} from an interactive Hermes session "
                                             "or the Desktop app first")
    if not master:
        return json.dumps({"success": False, "error_type": "unlock_cancelled",
                           "error": f"The user declined to unlock {backend.display_name}."})
    try:
        unlock_fn = getattr(backend, "unlock", None)
        if not callable(unlock_fn):
            raise RuntimeError(f"{backend.display_name} does not support interactive unlock.")
        unlock_fn(master)
    except Exception as exc:
        return json.dumps({"success": False, "error_type": "unlock_failed", "error": str(exc)[:300]})
    finally:
        del master
    return json.dumps({"success": True, "backend": backend.name})


def browser_vault_save_login(label: str = "", task_id: Optional[str] = None) -> str:
    """Ask the user (masked prompt on their surface) for the login of the CURRENT page, store it in the local
    vault bound to that origin, and fill the login at once. The values never enter the conversation."""
    # health: allow PLC0415 -- surfaces swap these callbacks per turn; the names are read at call time
    from agent.vault_backends.unlock import (VaultPromptUnavailable, can_prompt_here,
                                              get_save_login_prompt_callback)
    from agent.vault_store import get_vault_store

    effective_task_id = task_id or "default"
    # The supervisor's default page session is whatever tab it attached to first (on Browser Use that is
    # the daemon's blank tab); the login form lives in the tab with a password field, so focus that one.
    _focus_bound_origin(effective_task_id, "", "login")
    origin = _current_page_origin(effective_task_id)
    if not origin:
        return json.dumps(_unreadable_page_refusal(
            effective_task_id, "Open the site's login page first; the login is saved for that page's origin."))
    prompt = get_save_login_prompt_callback()
    if prompt is None or not can_prompt_here():
        return json.dumps({"success": False, "error_type": "prompt_unavailable",
                           "error": (f"This session cannot ask the user for a login (headless/cron/API). Tell them to run "
                                     f"`hermes vault add` or use Desktop → Settings → Passwords & Logins for {origin}.")})
    host = origin.split("://", 1)[-1]
    site = label.strip() or host
    try:
        answer = prompt(origin, host)  # the prompt names the site by host: the user recognises URLs, not agent labels
    except VaultPromptUnavailable:
        return _prompt_unavailable("save-login", "run `hermes vault add` or use Desktop → Settings → "
                                                 f"Passwords & Logins for {origin}")
    if not answer or not answer.get("password") or not answer.get("identifier"):
        return json.dumps({"success": False, "error_type": "save_declined",
                           "error": "The user chose not to save a login for this site. Do not ask again this turn."})
    identifier = str(answer["identifier"]).strip()
    id_type = "email" if "@" in identifier else ("phone" if _looks_like_phone(identifier) else "username")
    try:
        meta = get_vault_store().add_item("login", site, {"identifier_type": id_type, "identifier": identifier,
                                                        "password": str(answer["password"])}, origin=origin)
    except Exception as exc:
        return json.dumps({"success": False, "error_type": "save_failed", "error": str(exc)[:200]})
    finally:
        answer.clear()
    filled = json.loads(browser_vault_fill(meta.id, task_id=effective_task_id))
    return json.dumps({"success": True, "handle": meta.id, "origin": origin, "identifier": identifier,
                       "identifier_type": id_type, "fill": filled,
                       "next": filled.get("next") or "The login is saved but the fill did not land (see fill); call "
                                                     "browser_vault action=fill with this handle once the form is ready."},
                      ensure_ascii=False)


# Digits with the separators people type a number with ("+48 600 100 200", "(600) 100-200").
# The + may lead, or follow one "(" ("(+48) 600 ..."), as the tel read-back allows; nowhere else.
_RE_PHONE = re.compile(r"(?:\(\s*)?\+?[\d\s().-]+")


def _looks_like_phone(identifier: str) -> bool:
    """A typed phone number, however it is grouped: the fill reads a phone back as ``tel``, which
    lets a site's mask regroup the digits. Seven digits at least, so a short numeric handle stays a
    username. The identifier itself is stored as typed."""
    return bool(_RE_PHONE.fullmatch(identifier)) and sum(ch.isdigit() for ch in identifier) >= 7


_TAB_PROBES["otp"] = _deep_probe("input[autocomplete=one-time-code], input[name*=otp i], input[name*=code i], "
                                  "input[id*=otp i], input[id*=code i], input[name*=totp i], input[aria-label*=code i], "
                                  "input[type=tel][name$=pin i], input[type=tel][id$=pin i]",
                                  frames=True)


# ``CODE_FRAME_ORIGINS`` patterns are also compiled by the tab probe as JavaScript ``RegExp``s, so they keep
# to the syntax both engines read alike: literals, escapes, classes, non-capturing groups, alternation and
# the ``* + ?`` quantifiers. Checked at import, so a rule written outside it fails loudly instead of
# making every tab's probe throw.
_PORTABLE_PATTERN = re.compile(r"(?:\\[.\-/]|\[[a-z0-9\-]+\]|\(\?:|[a-z0-9:/\-)|*+?])*")


def _check_portable(rules: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...]) -> None:
    for pattern, _origins in rules:
        if not _PORTABLE_PATTERN.fullmatch(pattern.pattern):
            raise ValueError(f"CODE_FRAME_ORIGINS pattern outside the portable subset: {pattern.pattern!r}")


_check_portable(CODE_FRAME_ORIGINS)


def _code_frame_tab_probe(meta: Any = None) -> str:
    """A JS expression truthy on a tab that renders a frame a code may be typed into, by the frame element's
    ``src``: a ``CODE_FRAME_ORIGINS`` frame for the tab's own origin, and for a saved login (``meta``) a frame
    on another of its saved origins inside a tab on one of them (as ``code_frame_origins``). Only picks the
    TAB (the page scripts cannot see into the frame); the frame itself is found, attributed and checked
    through the browser afterwards."""
    pairs = [[pattern.pattern, list(origins)] for pattern, origins in CODE_FRAME_ORIGINS]
    if meta is not None and getattr(meta, "kind", None) == "login":
        saved = saved_origins(meta)
        pairs += [[re.escape(top), [o for o in saved if o != top]] for top in saved if len(saved) > 1]
    rules = json.dumps(pairs)
    return ("((rules) => { const here = window.location.origin; const want = rules.filter((r) => "
            "new RegExp('^(?:' + r[0] + ')$').test(here)).flatMap((r) => r[1]); if (!want.length) return false; "
            "const w = (root) => Array.from(root.querySelectorAll('*')).some((e) => (e.shadowRoot && w(e.shadowRoot)) "
            "|| ((e.tagName === 'IFRAME' || e.tagName === 'FRAME') && e.getClientRects().length !== 0 && (() => { "
            "try { return want.includes(new URL(e.src, document.baseURI).origin); } catch (_) { return false; } })())); "
            "return w(document); })(" + rules + ")")


_CODE_FIELD_TAB_PROBE = _TAB_PROBES["otp"]


def _code_tab_probe(meta: Any = None) -> str:
    """A code tab: a code box in the page (or a same-origin frame), or a frame a code may be typed into."""
    return "((" + _CODE_FIELD_TAB_PROBE + ") || (" + _code_frame_tab_probe(meta) + "))"


_TAB_PROBES["otp"] = _code_tab_probe()


def _saved_login(handle: str) -> tuple[Any, Any]:
    """(backend, meta) for a vault handle, or (None, None) when nothing is saved under it (or its manager is
    locked): enter_code then asks the user instead of minting a code."""
    from agent.vault_backends import UnlockRequired, backend_for_handle

    backend = backend_for_handle(handle) if handle else None
    if backend is None:
        return None, None
    try:
        return backend, backend.get_meta(handle)
    except UnlockRequired:
        return backend, None


@plugin_errors_as_refusal
def browser_vault_enter_code(handle: str = "", task_id: Optional[str] = None) -> str:
    """Second factor: fill the one-time code the CURRENT page asks for. If the saved login (``handle``) has an
    authenticator seed, the code is minted server-side and nobody is asked; otherwise the user is prompted on
    their surface for the code their phone/email/app shows. The code goes into the page over the supervisor
    socket and never enters the conversation. A saved login's code is only minted on its saved origin(s).

    The code box can sit in the page, in a same-origin frame of it, or in a cross-origin frame the page's
    origin vouches for (``CODE_FRAME_ORIGINS``: Google Payments' verification form inside a Google page).
    The code is typed as trusted input where no other frame can take the focus, else written by the browser's
    own insert command. With the user's consent (asked after the code is in) the form's own Verify/Submit
    button is pressed. The result carries counts, whether it was pressed and the page's visible answer."""
    effective_task_id = task_id or "default"
    backend, meta = _saved_login(handle)
    if meta is not None and meta.kind != "login":
        # A card or an address has no code to mint (a card's payment-verification code comes from its
        # statement): the user is asked, exactly as without a handle.
        backend, meta = None, None
    if meta is not None:
        # The tab probe also knows the frames this login vouches for (its other saved origins).
        page = _bound_page_origin(effective_task_id, meta, "otp", probe=_code_tab_probe(meta))
        if isinstance(page, dict):
            if page.get("error_type") == "origin_mismatch":
                page["next"] = ("If this page asks for the code of a different account, call enter_code without a "
                                "handle so the user is asked.")
            return json.dumps(page)
    else:
        _focus_bound_origin(effective_task_id, "", "otp")
        page = _current_page_check(effective_task_id)
        if page is None:
            return json.dumps(_unreadable_page_refusal(effective_task_id, "No page with a code field is open."))
    with _pinned_page_session(effective_task_id, page) as unpinned:
        if unpinned is not None:
            return json.dumps(unpinned)
        nonce = secrets.token_hex(8)
        with _stamps_removed(effective_task_id, nonce):
            return _enter_code_on_page(backend, handle, meta, page.origin, effective_task_id, nonce)


_NO_CODE_FIELD = {"success": False, "error_type": "no_code_field",
                  "error": ("No one-time-code field on the current page. If the site wants a passkey, hardware key or "
                            "an approval tap in an app, tell the user to complete it on their device and wait for the "
                            "page to move on.")}


# A rendered box a visitor can type into that the control inspection does not report (it reads <input> and
# <select> only): a <textarea> or an editable region, in the page, its open shadow roots or same-origin frames.
_OTHER_TYPING_AREA_PROBE = _deep_probe("textarea, [contenteditable]:not([contenteditable=false i])", frames=True)


def _page_has_other_typing_area(task_id: str) -> bool:
    """True when the current part shows a textarea or an editable region (or the answer cannot be read): a page
    with one is not a page that is only a code step, whatever its one <input> says."""
    res = _eval_js(task_id, _OTHER_TYPING_AREA_PROBE)
    return not (res.get("success") and _parse_json_result(res.get("result")) is False)


def _inspect_controls(task_id: str, nonce: str) -> list:
    """Every control of the current part (the page, or inside ``_in_frame`` one frame), stamped under
    ``nonce``; same-origin frames of the part are walked too. ``[]`` when it cannot be read."""
    from agent.vault_login_classifier import LoginControl, build_inspection_js

    inspect = _eval_js(task_id, build_inspection_js(nonce, frames=True))
    raw = _parse_json_result(inspect.get("result")) if inspect.get("success") else None
    if isinstance(raw, str):
        raw = _parse_json_result(raw)
    controls = []
    for r in raw if isinstance(raw, list) else []:
        if isinstance(r, dict):
            try:
                controls.append(LoginControl.from_dict(r))
            except (TypeError, ValueError):
                continue
    return controls


def _enter_code_on_page(backend: Any, handle: str, meta: Any, origin: str, effective_task_id: str,
                        nonce: str) -> str:
    """Find the page's code field (stamping under ``nonce``) and write the code (minted, else asked of the
    user) there. Where: a box the page declares or labels as a one-time code, in the page itself, else in a
    frame on an origin ``code_frame_origins`` allows for the page; only when there is no such box anywhere,
    a looser match (a box labelled just "Code", an unlabelled digit widget) in such a frame. The top page
    itself gets a strict match, or a loose "Code"/"PIN" box only when it is the page's one text box (a page
    that is just a code step, as Google's "Verify it's you" window): elsewhere on a page a loose box could be
    any one-character widget or "code" box, while an allowed frame is a verification form by the origin rule."""
    from agent.vault_login_classifier import classify_code_controls, classify_sole_code_box

    page_controls = _inspect_controls(effective_task_id, nonce)
    strict = classify_code_controls(page_controls, loose=False)
    if strict:
        return _enter_code_into(backend, handle, meta, origin, effective_task_id, nonce, strict, None)
    allowed = code_frame_origins(origin, meta)
    with _child_frames(effective_task_id, origin, allowed, nonce) as frames:
        parts: list[tuple[Optional[_FrameCtx], list]] = [(None, page_controls)]
        for frame in frames:
            with _in_frame(frame):
                parts.append((frame, _inspect_controls(effective_task_id, nonce)))
        for loose in (False, True):
            for frame, controls in parts:
                if loose and frame is None:
                    continue
                found = classify_code_controls(controls, loose=loose)
                if found:
                    with _in_frame(frame):
                        return _enter_code_into(backend, handle, meta, origin, effective_task_id, nonce, found, frame)
    # Last, a page that is only a code step: its one box, labelled just "Code" or "PIN" (Google's "Verify it's
    # you" window: "Enter the code"), on a page that says a code was sent. Never ahead of a frame's box.
    sole = classify_sole_code_box(page_controls, _visible_texts(effective_task_id, None, origin)[1] or "")
    if sole and _page_has_other_typing_area(effective_task_id):
        sole = []  # a rendered textarea or editable region: the page is more than a code step
    if sole:
        return _enter_code_into(backend, handle, meta, origin, effective_task_id, nonce, sole, None)
    return json.dumps(_NO_CODE_FIELD)


def _enter_code_into(backend: Any, handle: str, meta: Any, origin: str, task_id: str, nonce: str,
                     controls: list, frame: Optional[_FrameCtx]) -> str:
    """Get the code (minted, else from the user's masked prompt) and enter it into ``controls`` of the
    current part (``frame``, or the page when None)."""
    from agent.redact import register_vault_redaction_value
    # health: allow PLC0415 -- the vault store costs ~30 ms at tool discovery; only a vault call needs it
    from agent.vault_backends.unlock import (VaultPromptUnavailable, ask_code, can_prompt_here,
                                             get_code_prompt_callback)
    from agent.vault_login_classifier import build_otp_fills

    site = origin.split("://", 1)[-1]
    part_origin = frame.origin if frame is not None else origin

    def write(code: str, source: str, offer: Optional[dict[str, Any]] = None, agreed: Optional[bool] = None) -> str:
        register_vault_redaction_value(code)
        secret = {"code": code}
        fills = build_otp_fills(controls, code)
        target = {c.control.index: c.control for c in controls}
        limit = target[fills[0]["index"]].max_length if len(fills) == 1 and fills[0]["index"] in target else None
        if limit is not None and limit < len(code):
            # The code does not fit the one box it would go to: a per-digit widget whose box count is not the
            # code's length, or a box too short for it. Nothing is written rather than a cut code.
            boxes = sum(1 for c in controls if c.control.max_length == 1)
            where = f"{boxes} one-digit code boxes" if boxes > 1 else f"a code box for {limit} characters"
            return json.dumps({"success": False, "error_type": "code_length_mismatch",
                               "error": (f"The page has {where} but the code entered has {len(code)} characters. "
                                         "Nothing was entered; ask the user to check the code.")})
        before = _visible_texts(task_id, frame, origin)
        written = _write_code(task_id, fills, part_origin, nonce, secret)
        if not written.get("success"):
            return json.dumps(written)
        logger.info("vault enter_code: wrote %d box(es) in %s, typed=%s", written["filled"], part_origin,
                    written["typed"])
        out: dict[str, Any] = {"success": True, "filled_fields": written["filled"], "origin": origin,
                               "source": source, "typed": written["typed"]}
        if frame is not None:
            out["frame"] = frame.origin
        # Only a code the user typed: they are at the prompt already. A minted code is entered silently.
        submitted = None
        if source == "user":
            if agreed is None:
                # The card could not ask about the button (an older app): its own consent card asks now.
                submitted = _offer_code_submit(task_id, fills, part_origin, nonce, frame or site, code)
            else:
                submitted = _press_agreed_submit(task_id, fills, part_origin, nonce, code, offer, agreed)
        if submitted is not None:
            out.update(submitted)
        pressed = bool(out.get("submitted"))
        text = _result_text(task_id, frame, origin, before, code, split_widget=len(fills) > 1,
                            wait=_CODE_RESULT_WAIT_S if pressed else _CODE_SETTLE_S)
        if text:
            out["result_text"] = text
        if pressed:
            out["next"] = "Read result_text (the page's own answer) to see whether the code was accepted."
        elif out.get("submit_error"):
            out["next"] = (f"The code is entered but '{out['submit_button']}' could not be pressed "
                           f"({out['submit_error']}). Ask the user to press it.")
        elif out.get("submit_declined"):
            out["next"] = (f"The user chose not to press '{out['submit_button']}' in the code card. Do not press it "
                           "unless they ask.")
        elif out.get("submit_button"):
            # Not pressed: a decline, or no approval surface could ask (both answer "decline"); never assume which.
            out["next"] = (f"'{out['submit_button']}' was not pressed: the user declined, or no approval card could be "
                           "shown. Ask the user before submitting the form yourself.")
        else:
            out["next"] = "Submit the form (many sites auto-submit when the last digit lands)."
        # Belt and braces: the page's own strings the result carries (its text, a button label) never hold the
        # code. Hermes's fixed wording and the origins are left as they are.
        out = {k: _code_scrubbed(v, code) if k == "result_text" or (k == "submit_button" and len(code) >= _SHORT_CODE)
               else v for k, v in out.items()}
        del code, secret
        return json.dumps(out)

    if meta is not None:  # a saved login on its bound origin: mint + write inside the backend's fill_context
        written = write_backend_code(backend, handle, meta, origin, lambda code: write(code, backend.name))
        if written is not None:
            return written
    prompt = get_code_prompt_callback()
    if prompt is None or not can_prompt_here(prompt):
        return json.dumps({"success": False, "error_type": "prompt_unavailable",
                           "error": (f"{site} asks for a one-time code and this session cannot ask the user (headless/cron/API). "
                                     "Save an authenticator key for this login so codes can be generated automatically.")})
    hint = f"The code box is in the {frame.origin.split('://', 1)[-1]} form on this page." if frame is not None else ""
    # The form's own button, found before asking, so one card asks for the code AND whether to press it.
    offer = _find_code_submit(task_id, _submit_probe_fills(controls), part_origin, nonce, wait_enabled=False)
    try:
        answer = ask_code(prompt, site, hint, submit_label=offer["label"] if offer else "")
    except VaultPromptUnavailable:
        logger.info("vault enter_code: no attached app could show the code card for %s", site)
        return _prompt_unavailable("one-time-code", "open this chat in Hermes Desktop (or a Pantheon app that shows "
                                                    "code cards) and retry, enter the code on the page themselves, or "
                                                    "save an authenticator key for this login")
    code, problem = _clean_code(answer.code)
    logger.info("vault enter_code: code card answered for %s: %s, submit=%s", site, _code_shape(answer.code),
                answer.submit)
    if problem is not None:
        return json.dumps({"success": False, "error_type": "code_invalid", "error": problem})
    if not code:
        return json.dumps({"success": False, "error_type": "code_declined",
                           "error": "The user did not enter a code. Do not ask again this turn."})
    return write(code, "user", offer, answer.submit if offer else None)


# A one-time code is letters and digits; a person may group it with spaces, hyphens, dots or slashes ("604 217").
_CODE_GROUPING = re.compile(r"[\s.\-/()]")
_CODE_MAX = 12


def _clean_code(raw: str) -> tuple[str, Optional[str]]:
    """``(code, None)`` for an answer that is a one-time code (``""`` = declined), else ``("", reason)``.
    Anything but a short run of letters and digits (after the user's grouping) is not a code a person
    typed (a message, a refusal text), and nothing is entered."""
    code = _CODE_GROUPING.sub("", raw or "")
    if not code:
        return "", None
    if not code.isascii() or not code.isalnum() or len(code) > _CODE_MAX:
        return "", (f"The answer is not a one-time code ({_code_shape(raw)}). Nothing was entered; ask the user to "
                    "enter the code again.")
    return code, None


def _code_shape(raw: str) -> str:
    """A code answer described for logs and errors without its value: length and character classes."""
    raw = raw or ""
    kinds = [name for name, test in (("digits", str.isdigit), ("letters", str.isalpha), ("spaces", str.isspace))
             if any(test(ch) for ch in raw)]
    if any(not (ch.isalnum() or ch.isspace()) for ch in raw):
        kinds.append("symbols")
    return f"{len(raw)} characters ({', '.join(kinds) or 'empty'})"


def _write_code(task_id: str, fills: list[dict[str, Any]], part_origin: str, nonce: str,
                secret: dict[str, Any]) -> dict[str, Any]:
    """Write the code into its boxes in the current part: typed as trusted input (``Input.insertText``,
    focus asserted before every key, the same guards as a card) when no frame that could take the focus is
    there, else the guarded in-page write with the browser's insert command. ``{"success": True, "filled",
    "typed"}`` or a refusal (``success`` False, ``error_type``, ``error``) that never carries the code."""
    from agent.vault_login_classifier import build_fill_js
    from agent.vault_store import scrub_secret_from_text

    supervisor, insert_text, page_backend = _typing_channel(task_id)
    # A code frame may hold hidden helper frames of its own (Google Payments' does): they cannot take focus.
    clear = callable(insert_text) and page_backend is None and _card_frames_clear(task_id, part_origin,
                                                                                  hidden_frames_ok=True)
    if not clear:
        logger.info("vault enter_code: %s cannot be typed into (a frame that could take focus, or no trusted input "
                    "channel); the browser's insert command writes the code", part_origin)
    if clear:
        typed = _trusted_typing_fill(supervisor, task_id, fills, [], part_origin, nonce, secret, frames=True,
                                     hidden_frames_ok=True)
        if not typed.get("ok"):
            return {k: v for k, v in typed.items() if k not in ("ok", "filled_fields")}
        return {"success": True, "filled": int(typed.get("filled", 0) or 0), "typed": True}
    result = _eval_js_secret(task_id, build_fill_js(fills, expected_origin=part_origin, nonce=nonce, frames=True,
                                                    insert=True))
    if not result.get("success"):
        failed = {"success": False, "error": scrub_secret_from_text(str(result.get("error") or "fill failed"), secret)[:200]}
        if result.get("error_type"):
            failed["error_type"] = result["error_type"]
        return failed
    parsed = _parse_json_result(result.get("result"))
    if isinstance(parsed, str):
        parsed = _parse_json_result(parsed)
    if isinstance(parsed, dict) and parsed.get("refused") == "origin_changed":
        return {"success": False, "error_type": "origin_changed",
                "error": "The page navigated before the code could be entered. Nothing was written."}
    filled = int(parsed.get("filled", 0) or 0) if isinstance(parsed, dict) else 0
    if not filled:
        return {"success": False, "error_type": "fill_not_written", "filled_fields": 0,
                "error": "No code box accepted the code: nothing was entered."}
    if filled < len(fills):  # a digit box that was gone or refused: an incomplete code is never submitted
        return {"success": False, "error_type": "fill_incomplete", "filled_fields": filled,
                "error": (f"Only {filled} of the {len(fills)} code boxes took their part of the code. Nothing was "
                          "submitted; ask the user to check the boxes and finish the code themselves.")}
    return {"success": True, "filled": filled, "typed": False}


# After a code goes in, how long the page gets to answer: up to this long after its submit button was
# pressed, a short settle otherwise (a widget that submits itself on the last digit).
_CODE_RESULT_WAIT_S = 6.0
_CODE_SETTLE_S = 0.5
_CODE_RESULT_POLL_S = 0.25
_CODE_RESULT_STABLE_S = 1.0
_RESULT_TEXT_MAX = 400
_SHORT_CODE = 4


def _submit_probe_fills(controls: list) -> list[dict[str, Any]]:
    """The box the code form's button is looked up from before the code is known: the first box of a split
    widget (``build_otp_fills``' rule: one-digit boxes, one form, adjacent in DOM order), else the box a whole
    code would go to."""
    if not controls:
        return []
    singles = sorted((c.control for c in controls if c.control.max_length == 1), key=lambda c: c.index)
    if (len(singles) > 1 and len({c.form_index for c in singles}) == 1
            and all(b.index - a.index == 1 for a, b in itertools.pairwise(singles))):
        return [{"index": singles[0].index}]
    return [{"index": max(controls, key=lambda c: c.score).control.index}]


def _find_code_submit(task_id: str, fills: list[dict[str, Any]], part_origin: str, nonce: str, *,
                      wait_enabled: bool = True, code: str = "") -> Optional[dict[str, Any]]:
    """The code form's own Verify/Submit button beside ``fills``, stamped for a press: ``{"raw_label", "label",
    "enabled"}`` or None. ``wait_enabled`` gives a form a moment to enable it once it has validated the code.
    ``label`` is the page's text as shown to the user: without the code, and only ordinary characters."""
    from agent.vault_login_classifier import build_code_submit_js

    found: Any = None
    for attempt in range(_SUBMIT_ENABLE_TRIES if wait_enabled else 1):
        if attempt:
            time.sleep(_SUBMIT_ENABLE_WAIT_S)
        found = _parse_json_result(_eval_js(task_id, build_code_submit_js(fills, nonce, expected_origin=part_origin,
                                                                          frames=True)).get("result"))
        if not isinstance(found, dict) or found.get("found") is not True or found.get("enabled") is not False:
            break
    if not isinstance(found, dict) or found.get("found") is not True:
        return None
    raw_label = str(found.get("label") or "")
    return {"raw_label": raw_label, "label": _button_label(raw_label, code),
            "enabled": found.get("enabled") is not False}


def _button_label(raw_label: str, code: str = "") -> str:
    """A button's page text as it is shown to the user and returned: without the code (a code too short to
    scrub that appears in it leaves only "Submit"), and only ordinary characters."""
    if code and len(code) < _SHORT_CODE:
        shown = "" if code in raw_label else raw_label
    else:
        shown = _code_scrubbed(raw_label, code) if code else raw_label
    return re.sub(r"[^\w .,!?&()'/\[\]-]", "", shown).strip()[:40] or "Submit"


def _press_code_submit(task_id: str, fills: list[dict[str, Any]], part_origin: str, nonce: str, raw_label: str,
                       label: str) -> dict[str, Any]:
    """Press the stamped button labelled ``raw_label``: ``{"submit_button", "submitted"}`` plus ``submit_error``
    when the press was refused."""
    from agent.vault_login_classifier import build_code_submit_js

    # A write to the page: the secret path's admissions (the checked channel, a human holding the screen, and
    # in a frame the embedding page's origin) apply to the press.
    pressed = _eval_js_secret(task_id, build_code_submit_js(fills, nonce, expected_origin=part_origin, frames=True,
                                                            press=True, label=raw_label))
    verdict = _parse_json_result(pressed.get("result")) if pressed.get("success") else None
    if isinstance(verdict, dict) and verdict.get("pressed") is True:
        return {"submit_button": label, "submitted": True}
    # The cause, named by the page script's verdict when it answered, else by the refusal of the write itself.
    reason = None
    if isinstance(verdict, dict):
        reason = verdict.get("reason") or verdict.get("refused")
    reason = reason or pressed.get("error_type")
    return {"submit_button": label, "submitted": False,
            "submit_error": str(reason) if reason in _PRESS_REASONS else "press_refused"}


def _press_agreed_submit(task_id: str, fills: list[dict[str, Any]], part_origin: str, nonce: str, code: str,
                         offer: Optional[dict[str, Any]], agreed: bool) -> Optional[dict[str, Any]]:
    """The button the code card asked about (``offer``), pressed only when the user ticked it there
    (``agreed``) and it is still the same button with the same label now that the code is in."""
    if offer is None:
        return None
    # The label the card showed was read before the code was known: it is returned only without the code.
    offered = _button_label(offer["raw_label"], code)
    if not agreed:
        return {"submit_button": offered, "submitted": False, "submit_declined": True}
    found = _find_code_submit(task_id, fills, part_origin, nonce, code=code)
    if found is None:
        return {"submit_button": offered, "submitted": False, "submit_error": "not_found"}
    if found["raw_label"] != offer["raw_label"]:
        # The user agreed to press another button than the one the form shows now: nothing is pressed.
        return {"submit_button": found["label"], "submitted": False, "submit_error": "changed"}
    if not found["enabled"]:
        return {"submit_button": found["label"], "submitted": False, "submit_error": "button_disabled"}
    return _press_code_submit(task_id, fills, part_origin, nonce, found["raw_label"], found["label"])


def _offer_code_submit(task_id: str, fills: list[dict[str, Any]], part_origin: str, nonce: str,
                       where: Any, code: str) -> Optional[dict[str, Any]]:
    """Find the code form's own Verify/Submit button and, if the user agrees on the session's consent card,
    press it: the path for a code card that could not ask about the button itself (an older app). None when
    there is no such button; else ``{"submit_button": <label>, "submitted": bool}`` plus ``submit_error`` when
    it could not be pressed (still disabled, changed, gone, or the press was refused), which is never reported
    as the user's decline. ``where`` names the part for the consent card (the frame, or the page's host)."""
    found = _find_code_submit(task_id, fills, part_origin, nonce, code=code)
    if found is None:
        return None
    label = found["label"]
    if not found["enabled"]:
        return {"submit_button": label, "submitted": False, "submit_error": "button_disabled"}
    host = where.origin.split("://", 1)[-1] if isinstance(where, _FrameCtx) else str(where)
    if not _confirm_code_submit(label, host):
        return {"submit_button": label, "submitted": False}
    return _press_code_submit(task_id, fills, part_origin, nonce, found["raw_label"], label)


# The causes a press can report (the press script's own, the in-page origin guard's, and the refusals of
# the secret path it runs on); anything else is reported as ``press_refused``.
_PRESS_REASONS = ("not_found", "disabled", "changed", "origin_changed", "supervisor_required", "human_has_control",
                  "page_navigated", "eval_failed")
_SUBMIT_ENABLE_TRIES = 4
_SUBMIT_ENABLE_WAIT_S = 0.25


def _confirm_code_submit(label: str, host: str) -> bool:
    """The user's opt-in to pressing the code form's own button, asked after the code is in (the approval
    surface of the session, like a card fill). Any doubt or no answer is a no: the code stays typed."""
    from approval.prompt import request_elicitation_consent

    return request_elicitation_consent(
        f"Press '{label}' on {host}",
        f"Hermes entered your code into the {host} form. Press its '{label}' button now to submit it? "
        "The code never enters the conversation.",
        surface="vault-code-submit", title="Submit the code?") == "accept"


def _visible_texts(task_id: str, frame: Optional[_FrameCtx], origin: str) -> tuple[Optional[str], Optional[str]]:
    """The rendered text of the code's part (the frame) and of the page on ``origin``; None for a part that
    could not be read (a frame that navigated or closed, a page that left ``origin``)."""
    from agent.vault_login_classifier import build_visible_text_js

    def read(expected: str) -> Optional[str]:
        res = _eval_js(task_id, build_visible_text_js(expected))
        parsed = _parse_json_result(res.get("result")) if res.get("success") else None
        return str(parsed.get("text") or "") if isinstance(parsed, dict) and "text" in parsed else None

    part = None
    if frame is not None:
        with _in_frame(frame):
            part = read(frame.origin)
    with _in_frame(None):
        page = read(origin)
    return part, page


def _code_scrubbed(text: str, code: str) -> str:
    """``text`` without the code, however the page grouped it: up to three characters that are neither a
    letter nor a digit may stand between any two of its characters (``604 217``, ``604-217``, ``604/217``,
    ``(604) 217``, ``6 0 4 2 1 7``). A code shorter than ``_SHORT_CODE`` characters cannot be told apart
    from ordinary numbers in a text: then no page text is returned at all (``""``)."""
    if len(code) < _SHORT_CODE:
        return ""
    pattern = r"[^0-9A-Za-z]{0,3}".join(re.escape(ch) for ch in code)
    return re.sub(pattern, "[REDACTED]", text, flags=re.IGNORECASE)


def _page_line(line: str, code: str, *, split: bool) -> str:
    """One line of the page's answer as ``result_text`` may carry it, or ``""`` to drop it. The code in any
    grouping becomes ``[REDACTED]`` (``_code_scrubbed``), and so does any run of three or more digits that is
    a piece of it. After a per-digit widget, which may draw the typed digits one by one, every run of one or
    two digits becomes ``#`` as well. A line left with no letter or digit outside those marks says nothing
    and is dropped (a box's digit, a masked placeholder); a numeric reference the page answers with stays."""
    text = _code_scrubbed(line, code)

    def digits(m: re.Match[str]) -> str:
        run = m.group(0)
        if len(run) >= 3 and run in code:
            return "[REDACTED]"
        return "#" if split and len(run) <= 2 else run

    text = re.sub(r"\d+", digits, text)
    if not re.search(r"[A-Za-z0-9]", text.replace("[REDACTED]", "")):
        return ""
    return text


def _result_text(task_id: str, frame: Optional[_FrameCtx], origin: str, before: tuple[Optional[str], Optional[str]],
                 code: str, *, wait: float, split_widget: bool = False) -> str:
    """The lines the page shows now that it did not show before the code went in (the code's part first,
    then the page), once they stop changing or ``wait`` runs out, each through ``_page_line``. A part whose
    text could not be read before is not reported (everything in it would look new). Never the code."""
    def lines(text: Optional[str]) -> list[str]:
        return [ln.strip() for ln in (text or "").splitlines() if ln.strip()]

    if len(code) < _SHORT_CODE:  # a short code cannot be told apart from the page's own numbers
        return ""
    seen = set(lines(before[0])) | set(lines(before[1]))
    deadline = time.monotonic() + wait
    last: list[str] = []
    since = time.monotonic()
    while True:
        time.sleep(_CODE_RESULT_POLL_S)
        now = _visible_texts(task_id, frame, origin)
        fresh = [ln for i, text in enumerate(now) if before[i] is not None for ln in lines(text)]
        new = list(dict.fromkeys(ln for ln in fresh if ln not in seen))
        if new != last:
            last, since = new, time.monotonic()
        # A page answers in steps ("Verifying..." first): the answer is what holds for _CODE_RESULT_STABLE_S.
        if (last and time.monotonic() - since >= _CODE_RESULT_STABLE_S) or time.monotonic() >= deadline:
            break
    # Scrubbed line by line and cut at a whole line, so the cap never splits a line or a [REDACTED] mark.
    kept: list[str] = []
    for line in filter(None, (_page_line(ln, code, split=split_widget) for ln in last)):
        if len(" / ".join([*kept, line])) > _RESULT_TEXT_MAX:
            if not kept:  # one line longer than the cap: cut at a word, never inside a [REDACTED] mark
                cut = line[:_RESULT_TEXT_MAX]
                mark = cut.rfind("[")
                if mark != -1 and "]" not in cut[mark:]:
                    cut = cut[:mark]
                elif " " in cut and len(line) > _RESULT_TEXT_MAX and line[_RESULT_TEXT_MAX] != " ":
                    cut = cut.rsplit(" ", 1)[0]
                kept.append(cut.rstrip())
            break
        kept.append(line)
    return " / ".join(kept)


@plugin_errors_as_refusal
def browser_vault_fill(handle: str, task_id: Optional[str] = None, *, with_identifier: bool = True) -> str:
    """Fill the current page's login from a vault handle: the identifier and the password.

    The identifier is typed as trusted browser input: a normal input tool writes the value into
    the DOM without React/Vue/MUI accepting it, and the page then re-renders the field empty. The
    password goes by the guarded JS write on its stamped control (never a keystroke, which lands
    wherever focus is). Both are read back. A card's text fields are typed too (Google Payments keeps
    a card written by script out of its form), when no frame that could take the focus is on the page;
    otherwise, and for an address, the guarded JS write.
    Pass ``with_identifier=False`` to write the password only.
    The password is resolved server-side and never enters a result; the result reports only
    counts and metadata.
    """
    from agent.vault_backends import UnlockRequired, backend_for_handle

    effective_task_id = task_id or "default"
    backend = backend_for_handle(handle)
    if backend is not None and backend.needs_unlock and not backend.is_unlocked():
        unlocked = json.loads(browser_vault_unlock(backend.name))
        if not unlocked.get("success"):
            return json.dumps(unlocked)

    try:
        meta = backend.get_meta(handle) if backend is not None else None
    except UnlockRequired:
        return json.dumps({"success": False, "error_type": "unlock_required",
                           "error": f"{backend.display_name} locked again; call browser_vault action=unlock."})
    if backend is None or meta is None:
        return json.dumps(
            {
                "success": False,
                "error": (
                    f"No vault item with handle {handle!r}. Use browser_vault action=list. "
                    "To save a credential: run `hermes vault add` in a terminal, or "
                    "in the desktop app open Settings → Credential Vault."
                ),
            }
        )
    # Origin binding pre-check (the authoritative re-check runs inside the fill script), before the user is
    # asked to confirm a card, before the backend's fill_context is entered and before any value is resolved.
    page = _bound_page_origin(effective_task_id, meta, meta.kind)
    if isinstance(page, dict):
        return json.dumps(page)
    # A card the user already approved for this spend in the issuer's app (Link) is filled without a
    # second prompt; the exact-origin guard above still binds it to the approved merchant.
    if meta.kind == "payment" and not _preapproval_unspent(meta) \
            and not _confirm_payment_fill(meta.label, page.origin):
        return json.dumps({"success": False, "error_type": "payment_declined",
                           "error": "The user did not confirm filling this payment card. Do not retry; ask them instead."})

    with backend.fill_context(), _pinned_page_session(effective_task_id, page) as unpinned:
        refusal = unpinned or snapshot_refusal(backend, handle, meta, page.origin)
        if refusal is not None:
            return json.dumps(refusal)
        nonce = secrets.token_hex(8)  # binds this fill to THIS inspection's stamps
        with _stamps_removed(effective_task_id, nonce), \
                _card_frames(effective_task_id, meta, page.origin, nonce) as frames:
            return _fill_bound_page(backend, handle, meta, page.origin, effective_task_id, nonce, with_identifier,
                                    frames)


def _identifier_fill(classified: list, raw_controls: list[dict[str, Any]],
                     password_fill: list[dict[str, Any]], identifier: str,
                     identifier_type: Optional[str] = None) -> list[dict[str, Any]]:
    """The username/email/phone control for a user-chosen login.

    With a password field, only a control in the password's form is a candidate (a formless
    password takes only formless controls): a newsletter or search box in another form is never
    the identifier. The best classified candidate wins; when none was classified, the fallback
    takes the single other text box in that form that the classifier does not exclude outright —
    a phone entry on a framework form often carries no autocomplete, name, id or placeholder at
    all, so there is nothing to score. On an identifier-only step (no password field yet) the
    best classified control on the page is the whole fill (formless first, as before).

    A saved phone number is read back as ``tel`` whatever box it went into: only ``tel`` lets a
    display mask regroup the digits ("+48 600 100 200"), and the box's own guess (``username``, or
    nothing at all in the fallback) would report a correctly masked number as reverted.
    """
    if not identifier:
        return []
    from agent.vault_login_classifier import classify_otp_controls

    phone = identifier_type == "phone"
    anchor = password_fill[0]["index"] if password_fill else None
    form = next((c.control.form_index for c in classified if c.control.index == anchor), None)

    # A box enter_code would write the code into (one-time-code, or a code/OTP/2FA name or label) is not the
    # identifier unless the page declares a login token on it (score 100): a type=tel code box would otherwise
    # be classified as a phone and outscore a labelled username box.
    fields = [c for c in classified if c.token in ("username", "email", "tel")
              and (anchor is None or c.control.form_index == form)
              and (c.score == 100 or not classify_otp_controls([c.control]))]
    if fields:
        best = min(fields, key=lambda c: (c.control.form_index != form, -c.score, c.control.index))
        return [{"index": best.control.index, "token": "tel" if phone else best.token, "value": identifier}]
    if anchor is None:
        return []
    box = _single_unclassified_box(raw_controls, form, {f["index"] for f in password_fill})
    return [] if box is None else [{"index": box, "token": "tel" if phone else "username", "value": identifier}]


def _single_unclassified_box(raw_controls: list[dict[str, Any]], form: Optional[int], taken: set) -> Optional[int]:
    """The index of the only text box in ``form`` outside ``taken`` that is neither excluded nor a code
    box, or None when there is none or more than one (ambiguous: fill nothing rather than guess)."""
    from agent.vault_login_classifier import LoginControl, classify_otp_controls, is_excluded_login_control

    candidates = []
    for raw in raw_controls:
        if not isinstance(raw, dict):
            continue
        try:
            control = LoginControl.from_dict(raw)
        except (TypeError, ValueError):
            continue
        if control.index in taken or control.type not in ("text", "tel", "email"):
            continue
        # A one-time-code or new-password box is never the identifier, classified or not.
        if control.form_index != form or is_excluded_login_control(control) or classify_otp_controls([control]):
            continue
        candidates.append(control.index)
    return candidates[0] if len(candidates) == 1 else None


def _trusted_typing_fill(supervisor: Any, task_id: str, type_fills: list[dict[str, Any]],
                         js_fills: list[dict[str, Any]], page_origin: str, nonce: str,
                         secret: dict[str, Any], *, frames: bool = False,
                         hidden_frames_ok: bool = False) -> dict[str, Any]:
    """Fill a login's identifier, or a card's text fields, with CDP TRUSTED typing (``Input.insertText``).

    A framework-controlled input (React/Vue/MUI) accepts a trusted input event and rejects a
    JS value write: the page sees the same ``input`` event a human keystroke produces.
    ``Input.insertText`` types into whatever element holds focus, so the focus is asserted
    immediately before every insert (``build_focus_js``) — once per field, and before every key of
    a key-by-key retype — and every insert is pinned to the page session the fill started on; the
    value is read back after it
    (``build_fill_verify_js``). A focus that drifted, or a value the page reverted, aborts the
    whole fill: nothing further is typed (the caller removes this fill's inspection stamps).

    ``js_fills`` (the password, ``select`` / checkbox / radio controls) go by the guarded JS write
    (``build_fill_js``) on their stamped controls, never by keystroke.

    ``frames=True`` (a card): the fields may sit in a same-origin child frame of the bound page, and
    every script of the fill walks those frames (``build_focus_js`` follows focus into them).

    Returns ``{"ok": True, "filled": n, "landed": n, "reverted": n}`` or
    ``{"ok": False, "success": False, "error_type": ..., "error": ...}``.
    """
    from agent.vault_login_classifier import (
        build_clear_js,
        build_fill_js,
        build_fill_verify_js,
        build_focus_js,
        build_origin_check_js,
    )
    from agent.vault_store import scrub_secret_from_text

    last = {"failure": None, "document": None}  # the latest script's refusal, and its document

    def _abort(error_type: str, message: str) -> dict[str, Any]:
        # A script refused because the channel moved or a human took over names that cause, not the
        # check it broke (focus_lost, origin_changed): the caller retries or stops on it.
        moved = _channel_refusal(last["failure"])
        if moved is not None:
            return {"ok": False, **moved}
        return {"ok": False, "success": False, "error_type": error_type, "filled_fields": 0,
                "error": scrub_secret_from_text(message, secret)}

    def _script(expression: str) -> Any:
        res = _eval_js_secret(task_id, expression)
        last["failure"] = None if res.get("success") else res
        last["document"] = res.get("document")
        if not res.get("success"):
            return None
        parsed = _parse_json_result(res.get("result"))
        if isinstance(parsed, str):
            parsed = _parse_json_result(parsed)
        return parsed

    # Every keystroke goes to the page session this fill validated, the one its focus checks ran on.
    # If another tool moves the supervisor to a different page session (focus_page, a reconnect), the
    # next keystroke is refused rather than typed into a page the focus check never looked at.
    pin = _fill_pin.get()
    pinned = pin.session if pin is not None else None
    if not pinned:
        return _abort("fill_unverified", "The browser has no attached page to type into; nothing was written.")

    def _insert(text: str, document: Any) -> Optional[dict[str, Any]]:
        # The same write-time admissions every secret script gets (_eval_js_secret): the channel the
        # origin check ran on (a plugin page that took the task during the focus check leaves the CDP
        # session and document as they were), and the screen a human can have taken since.
        if _eval_channel(task_id)[2] is not None:
            return _abort("supervisor_required", _MOVED_WHILE_TYPING)
        taken = _human_lease_refusal(task_id)
        if taken is not None:
            return _abort("human_has_control", taken["error"])
        # Typed only into the document the focus check ran on (``document``): a redirect that
        # committed since is refused by the supervisor.
        frame = _frame_ctx.get()
        if frame is None:
            typed = supervisor.insert_text(text, session_id=pinned, document=document)
        else:
            # Into a card frame: the supervisor also checks, right before the key, that the frame still
            # holds the checked document and that the top page is on the bound origin with its focus on
            # this frame's element.
            typed = supervisor.insert_text_frame(text, session_id=pinned, frame_id=frame.frame_id, document=document,
                                                 page_origin=frame.page_origin)
        if typed.get("ok"):
            return None
        error_type, message = _INSERT_REFUSALS.get(typed.get("code"), ("fill_unverified", ""))
        return _abort(error_type, message or ("The browser refused the trusted input for one field: "
                                              f"{scrub_secret_from_text(str(typed.get('error') or 'input failed'), secret)}"))

    # The page that holds the stamps must still be the bound origin: the supervisor's tab can
    # have navigated between the inspection and the first keystroke.
    origin = _script(build_origin_check_js(page_origin))
    if not isinstance(origin, dict) or origin.get("refused") == "origin_changed":
        found = origin.get("found") if isinstance(origin, dict) else None
        return _abort("origin_changed",
                      f"Refused: the page navigated away from the bound origin ({page_origin}) "
                      f"before the value could be typed (now on {found or 'unknown'}). Nothing was written.")

    filled = 0
    # The password and non-text controls (select, checkbox, radio) go by the JS write.
    if js_fills:
        js_result = _script(build_fill_js(js_fills, expected_origin=page_origin, nonce=nonce, frames=frames))
        if not isinstance(js_result, dict):
            return _abort("fill_unverified", "The page could not be written to; nothing was filled.")
        if js_result.get("refused") == "origin_changed":
            return _abort("origin_changed",
                          f"Refused: the page navigated away from the bound origin ({page_origin}) "
                          f"before the fill could run (now on {js_result.get('found') or 'unknown'}). "
                          "Nothing was written.")
        filled += int(js_result.get("filled", 0) or 0)

    def _type_field(f: dict[str, Any]) -> Optional[dict[str, Any]]:
        """Type one field, read it back, and retype key by key when a mask mangled it.

        Returns ``None`` when the field holds exactly the value we typed, or a finished refusal.
        """
        def _verify() -> Any:
            return _script(build_fill_verify_js([f], nonce=nonce, expected_origin=page_origin, unstamp=False,
                                                frames=frames))

        def _holds(checked: Any) -> bool:
            return (isinstance(checked, dict)
                    and int(checked.get("landed", 0) or 0) == 1
                    and not int(checked.get("reverted", 0) or 0))

        def _focused_insert(text: str, *, refocus: bool = True) -> Optional[dict[str, Any]]:
            # The focus check is the last script before the key: nothing runs between it and the insert.
            return _frames_clear() or _assert_focus(refocus=refocus) or _insert(text, last["document"])

        def _frames_clear() -> Optional[dict[str, Any]]:
            # A card key goes only while the browser still lists no frame the scripts cannot see and the
            # page holds no rendered frame they cannot see into: checked before EVERY insert (the bulk
            # one and each key of a retype), ahead of the focus check, which re-walks the visible frames.
            if not frames or _card_frames_clear(task_id, page_origin, hidden_frames_ok=hidden_frames_ok):
                return None
            return _abort("frame_on_page", "Refused: a frame that could take the focus is on the page; "
                                           "nothing further was typed.")

        def _assert_focus(*, refocus: bool = True) -> Optional[dict[str, Any]]:
            focus = _script(build_focus_js([f], nonce, expected_origin=page_origin, refocus=refocus, frames=frames))
            if isinstance(focus, dict) and focus.get("focused") == f["index"]:
                return None
            if isinstance(focus, dict) and focus.get("refused") == "frame_on_page":
                return _abort("frame_on_page", "Refused: a frame appeared on the page before the value could be typed; "
                                               "a frame can take the focus. Nothing further was typed.")
            if isinstance(focus, dict) and focus.get("refused") == "origin_changed":
                return _abort("origin_changed",
                              f"Refused: the page navigated away from the bound origin ({page_origin}) "
                              f"while the value was being typed (now on {focus.get('found') or 'unknown'}). "
                              "Nothing further was typed.")
            tag = focus.get("tag") if isinstance(focus, dict) else None
            found = focus.get("found") if isinstance(focus, dict) else None
            return _abort("focus_lost",
                          f"Refused: focus moved off the target field (tag {tag or 'unknown'}, "
                          f"focus now on {found or 'nothing'}) before the value could be typed. "
                          "Nothing further was typed.")

        aborted = _focused_insert(f["value"])
        if aborted:
            return aborted
        verified = _verify()
        if not isinstance(verified, dict):
            return _abort("fill_unverified",
                          "The page could not be read back after the value was typed; "
                          "treating the fill as failed.")
        if _holds(verified):
            return None

        # A bulk insert lands wrong in a masked field (phone, date, card): the mask drops or
        # reformats characters as they stream in. Clear it and type the value one key at a time,
        # the way a person does, then read it back again.
        # Focus is asserted before EVERY key: a page can move it after the first one, and the rest
        # of the value would land in whatever took it. Only the first key may (re)focus the field.
        _script(build_clear_js([f], nonce, expected_origin=page_origin, frames=frames))
        for position, char in enumerate(str(f["value"])):
            aborted = _focused_insert(char, refocus=position == 0)
            if aborted:
                return aborted
            time.sleep(_TYPE_PER_KEY_DELAY_S)
        verified = _verify()
        if _holds(verified):
            return None
        return _abort("fill_reverted",
                      "The page rejected the value: the field did not hold it after it was "
                      "typed key by key. Nothing is filled.")

    for f in type_fills:
        aborted = _type_field(f)
        if aborted:
            return aborted

    return {"ok": True, "filled": filled + len(type_fills)}


# ``insert_text`` refusals that name a page move, mapped to the cause the fill reports.
_INSERT_REFUSALS = {
    "session_changed": ("supervisor_required", _MOVED_WHILE_TYPING),
    "document_changed": ("page_navigated", "The page navigated after the focus check, before the value could be "
                                           "typed. Nothing further was typed; retry once the page settles."),
    # A card frame (``insert_text_frame``).
    "frame_unknown": ("page_navigated", "The page navigated after the focus check, before the value could be "
                                        "typed. Nothing further was typed; retry once the page settles."),
    "frame_not_focused": ("focus_lost", "Refused: the page's focus left the card frame before the value could be "
                                        "typed. Nothing further was typed."),
    "origin_changed": ("origin_changed", "Refused: the page embedding the card frame left the bound origin before "
                                         "the value could be typed. Nothing further was typed."),
}


def _channel_refusal(failure: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """The refusal to report when a failed script names a moved channel or a human takeover, else None.

    A move is reported with the fixed ``_MOVED`` text (the browser's own error text stays out of the
    result); a takeover with the lease's text, which is Hermes's.
    """
    if not failure or failure.get("error_type") not in ("supervisor_required", "human_has_control",
                                                        "origin_changed", "page_navigated"):
        return None
    # A takeover's text is the lease's; a card frame's moved embedding page or document has Hermes's own
    # fixed text (``_frame_eval``). Both are Hermes's, never the browser's.
    text = _MOVED["error"] if failure["error_type"] == "supervisor_required" else failure.get("error")
    return {"success": False, "error_type": failure["error_type"], "filled_fields": 0, "error": str(text or "")}


def _typing_channel(task_id: str) -> tuple[Optional[CDPSupervisor], Any, Optional[BrowserBackend]]:
    """The trusted-typing channel for a task: ``(supervisor, insert_text, page_backend)``.

    A plugin or preview page backend owns the page and has no CDP channel: asking the supervisor for
    one would attach a managed browser to a preview-only session. When no supervisor is reachable the
    first two are None and the caller stays on the JS path.
    """
    page_backend, _session, moved = _eval_channel(task_id)
    if moved is not None:  # the JS path's first script reports the refusal
        return None, None, None
    if page_backend is not None:
        return None, None, page_backend
    try:
        supervisor = _ensure_supervisor(task_id)
    except Exception as exc:  # health: allow BLE001 -- a missing supervisor is not a fill failure
        logger.debug("vault fill: supervisor unavailable for trusted typing (%s)", exc)
        return None, None, None
    if _frame_ctx.get() is not None:
        return supervisor, getattr(supervisor, "insert_text_frame", None), None
    return supervisor, getattr(supervisor, "insert_text", None), None


def _js_write(task_id: str, fills: list[dict[str, Any]], page_origin: str, nonce: str,
              secret: dict[str, str], *, frames: bool = False, insert: bool = False) -> dict[str, Any]:
    """Write the fields with the JS fill script (no CDP channel: page/plugin backends).

    Returns ``{"success": True}`` or a refusal dict ready to be serialised: the caller does not have
    to interpret anything. Every error string is scrubbed of the secret before it leaves.
    """
    from agent.vault_login_classifier import build_fill_js
    from agent.vault_store import scrub_secret_from_text

    fill_result = _eval_js_secret(task_id, build_fill_js(fills, expected_origin=page_origin, nonce=nonce,
                                                          frames=frames, insert=insert))
    if not fill_result.get("success"):
        out = {"success": False, "error": scrub_secret_from_text(str(fill_result.get("error") or "fill failed"), secret)}
        if fill_result.get("error_type"):
            out["error_type"] = fill_result["error_type"]
        return out
    parsed = _parse_json_result(fill_result.get("result"))
    if isinstance(parsed, str):
        parsed = _parse_json_result(parsed)
    if isinstance(parsed, dict) and parsed.get("refused") == "origin_changed":
        return {"success": False, "error_type": "origin_changed",
                "error": ("Refused: the page navigated away from the bound origin "
                          f"({page_origin}) before the fill could run "
                          f"(now on {parsed.get('found') or 'unknown'}). Nothing was written.")}
    wrote = int(parsed.get("filled", 0) or 0) if isinstance(parsed, dict) else 0
    if not wrote:
        return {"success": False, "error_type": "fill_not_written", "filled_fields": 0,
                "error": "No field accepted the write: nothing was filled on this page."}
    return {"success": True}


def _read_back(task_id: str, fills: list[dict[str, Any]], nonce: str, page_origin: str, *,
               frames: bool = False) -> dict[str, Any]:
    """Poll the filled controls until the page has kept every value for ``_FILL_VERIFY_STABLE_S``.

    A miss resets the window; a fill that has not landed in full by ``_FILL_VERIFY_CEILING_S`` is
    reported as reverted, so the longest wait is the ceiling plus one stability window.

    The fill's own count is a claim about the write; this is the claim about the page. A controlled
    input (React/Vue/MUI) reverts a value it did not accept, and a re-rendered field loses its stamp.
    Polling rather than sleeping once: a mask reformat or a late revert writes twice, and the second
    write is the one that matters. Counts only — no value leaves the page. Each poll re-asserts
    ``page_origin`` in the page: a login that submits on input can land on the next page mid-poll.
    """
    from agent.vault_login_classifier import build_fill_verify_js

    expected = len(fills)
    started = time.monotonic()
    held_since: Optional[float] = None
    landed = 0
    reverted = 0
    while True:
        time.sleep(_FILL_VERIFY_INTERVAL_S)
        verify = _eval_js_secret(task_id, build_fill_verify_js(fills, nonce=nonce, expected_origin=page_origin,
                                                               unstamp=False, frames=frames))
        moved = _channel_refusal(verify)
        if moved is not None:
            return moved
        verified = _parse_json_result(verify.get("result")) if verify.get("success") else None
        if isinstance(verified, str):
            verified = _parse_json_result(verified)
        if isinstance(verified, dict) and verified.get("refused") == "origin_changed":
            return {"success": False, "error_type": "origin_changed", "filled_fields": 0,
                    "error": (f"The page left the bound origin ({page_origin}) before the fill could be read "
                              f"back (now on {verified.get('found') or 'unknown'}); treating it as failed.")}
        if not isinstance(verified, dict):
            return {"success": False, "error_type": "fill_unverified", "filled_fields": 0,
                    "error": "The page could not be read back; treating the fill as failed rather than claiming it landed."}
        landed = int(verified.get("landed", 0) or 0)
        reverted = int(verified.get("reverted", 0) or 0)
        now = time.monotonic()
        if landed < expected:
            held_since = None
            if now - started >= _FILL_VERIFY_CEILING_S:
                break
            continue
        held_since = now if held_since is None else held_since
        if now - held_since >= _FILL_VERIFY_STABLE_S:
            break
    if landed < expected:
        return {"success": False, "error_type": "fill_reverted", "filled_fields": 0,
                "error": (f"The page did not keep the value: {reverted} of {expected} field(s) reverted "
                          "or were re-rendered. Nothing is filled.")}
    return {"success": True, "landed": landed}


def _fill_bound_page(backend: Any, handle: str, meta: Any, page_origin: str, effective_task_id: str,
                     nonce: str, with_identifier: bool = False, frames: tuple[_FrameCtx, ...] = ()) -> str:
    """Inspect the page (stamping under ``nonce``), resolve the item's secret and write it; runs inside
    the backend's fill_context after the origin guard passed. ``with_identifier`` also writes the
    login's (non-secret) identifier. A card also goes into the card frames ``frames`` of the page
    (``_card_frames``): processor-hosted fields (Stripe Elements) or the item's own other saved origin.

    The page comes first, then each frame. A part with no matching field is skipped; the first part
    whose write or read-back fails ends the fill with its refusal (nothing further is written). The
    secret is resolved once, and registered for redaction before the first write anywhere."""
    secret: dict[str, Any] = {}
    parts: list[tuple[Optional[_FrameCtx], dict[str, Any]]] = []
    skipped: Optional[dict[str, Any]] = None
    for frame in (None, *frames):
        with _in_frame(frame):
            part = _fill_part(backend, handle, meta, frame.origin if frame else page_origin, effective_task_id,
                              nonce, with_identifier, secret)
        if "refusal" not in part:
            parts.append((frame, part))
            continue
        # The page's own inspection failing is the fill failing; a frame that cannot be inspected (it
        # navigated, its origin no longer matches) or holds no matching field is just not filled.
        if part["stage"] == "write" or (frame is None and part["stage"] == "inspect"):
            refusal = dict(part["refusal"])
            if parts:  # an earlier part (the page, a frame) already holds its fields: say so
                refusal["filled_fields"] = sum(p["landed"] for _f, p in parts)
                refusal["fields"] = sorted(t for _f, p in parts for t in p["fields"])
                refusal["error"] = (str(refusal.get("error") or "") + " The fields listed in `fields` were filled "
                                    "before this; nothing further was written.").strip()
            return json.dumps(refusal)
        skipped = skipped or part["refusal"]
    if not parts:
        return json.dumps(skipped)

    landed = sum(p["landed"] for _f, p in parts)
    out = {"success": True, "filled_fields": landed, "backend": backend.name,
           "kind": meta.kind, "origin": page_origin}
    if meta.kind == "login":
        identifier_fill = parts[0][1]["identifier_fill"]
        # The read-back passed, so every targeted field holds its value: the identifier was filled
        # exactly when one was targeted.
        out["identifier_filled"] = bool(identifier_fill)
        out["next"] = _login_next(meta, identifier_filled=bool(identifier_fill))
    if meta.kind != "login":
        out["fields"] = sorted(t for _f, p in parts for t in p["fields"])  # the controls targeted, never values
    framed = sorted({f.origin for f, _p in parts if f is not None})
    if framed:
        out["frames"] = framed  # the card frames' origins that took a field
    if meta.kind == "payment":
        # Typed as trusted input, or written by script (no CDP channel, or a frame that could take the
        # focus is on the page): a site that ignores a value written by script still shows it empty.
        # Judged on the parts that hold a card field (a ZIP box on the merchant page beside a card frame
        # says nothing about how the card went in).
        card_parts = [p for _f, p in parts if any(t.startswith("cc-") for t in p["fields"])] or [p for _f, p in parts]
        typed_input = all(p["typed"] for p in card_parts)
        out["typed"] = typed_input
        if not typed_input:
            out["next"] = ("The card was written in the page, not typed. If the site still reports the fields "
                           "empty or invalid, ask the user to type or paste the card details themselves.")
    return json.dumps(out)


def _fill_part(backend: Any, handle: str, meta: Any, page_origin: str, effective_task_id: str, nonce: str,
               with_identifier: bool, secret: dict[str, Any]) -> dict[str, Any]:
    """Fill one part of the bound page: the page itself, or (inside ``_in_frame``) one card frame, where
    ``page_origin`` is the frame's own origin and every script goes to the frame. ``secret`` is the
    item's resolved secret, shared by the parts (resolved here on first use).

    Returns ``{"landed", "fields", "typed", "identifier_fill"}`` or ``{"refusal": <result>, "stage"}``,
    ``stage`` being ``inspect`` (the controls could not be read), ``match`` (no field for this item) or
    ``write`` (resolving, writing or reading back failed: the fill stops there)."""
    from agent.redact import register_vault_redaction_value
    from agent.vault_login_classifier import (
        ClassifiedLoginControl,
        LoginControl,
        build_inspection_js,
        classify_checkout_control,
        classify_login_control,
        select_checkout_fills,
        select_password_fill,
    )
    from agent.vault_backends import UnlockRequired
    from agent.vault_store import ADDRESS_FIELDS, PAYMENT_FIELDS

    def refused(stage: str, result: dict[str, Any]) -> dict[str, Any]:
        return {"refusal": result, "stage": stage}

    # ── Inspect + classify page controls ────────────────────────────────────
    # A card or address form can sit in a same-origin child frame of the bound page (Google Payments):
    # a checkout fill walks those frames, a login never does.
    frames = meta.kind != "login"
    inspect = _eval_js(effective_task_id, build_inspection_js(nonce, frames=frames))
    if not inspect.get("success"):
        return refused("inspect", {"success": False,
                                   "error": f"Could not inspect page inputs: {inspect.get('error', 'eval failed')}"})
    raw_controls = _parse_json_result(inspect.get("result"))
    if isinstance(raw_controls, str):
        raw_controls = _parse_json_result(raw_controls)
    if not isinstance(raw_controls, list):
        return refused("inspect", {"success": False, "error": "Page input inspection returned no usable controls."})

    classify = classify_login_control if meta.kind == "login" else classify_checkout_control
    classified: list[ClassifiedLoginControl] = []
    # Every inspected control's type, classified or not: the identifier fallback picks an
    # unclassified text box, and it is typed like any other text field.
    type_by_index: dict[int, str] = {}
    for raw in raw_controls:
        if not isinstance(raw, dict):
            continue
        control = LoginControl.from_dict(raw)
        type_by_index[control.index] = control.type
        result = classify(control)
        if result is not None:
            classified.append(result)
    if not classified:
        return refused("match", {"success": False, "error": f"No {meta.kind} form fields were found on the current page."})

    # ── Resolve secret and fill (secret never enters any logged string) ─────
    identifier_fill: list[dict[str, Any]] = []
    try:
        if meta.kind == "login":
            if not secret:
                secret["password"] = backend.resolve_password(handle)
            fills = select_password_fill(classified, secret["password"])
            if with_identifier:
                identifier_fill = _identifier_fill(classified, raw_controls, fills, str(meta.identifier or ""),
                                                   meta.identifier_type)
                fills += identifier_fill
        else:
            if not secret:
                secret.update(backend.resolve_secret(handle))
            fills = select_checkout_fills(classified, secret, PAYMENT_FIELDS if meta.kind == "payment" else ADDRESS_FIELDS)
    except UnlockRequired:
        return refused("write", {"success": False, "error_type": "unlock_required",
                                 "error": f"{backend.display_name} locked again; call browser_vault action=unlock."})
    if not fills:
        return refused("match", {"success": False,
                                 "error": f"No fillable {meta.kind} field matched the saved item on this page."})

    # Register the secret bytes with the model-egress redaction boundary
    # BEFORE they touch the page: any later browser_* result (including
    # browser_cdp Runtime.evaluate reads) that echoes them is scrubbed.
    # Address values are not secrets but the card fields are: register every payment value.
    for value in (secret.values() if meta.kind == "payment" else [secret.get("password", "")]):
        register_vault_redaction_value(value)

    # Trusted typing (CDP ``Input.insertText``) types the identifier and the card's text fields when
    # the task's CDP supervisor is available: a controlled input (React/Vue/MUI) accepts a trusted
    # input event and rejects a JS value write, and Google Payments keeps a card written by script
    # out of its form. ``Input.insertText`` types into whatever holds focus, so the focus is
    # asserted immediately before every single keystroke (build_focus_js) and the value is read
    # back after it. A page backend (plugin browser) has no CDP channel: that path stays on JS.
    supervisor, insert_text, page_backend = _typing_channel(effective_task_id)
    # The trusted path types into the SUPERVISOR's page: only use it when that page is the page the
    # inspection stamped (no plugin page backend in front of it), and only with no frame on the page
    # that could take the focus between the check and the key: for a login any frame at all, for a
    # card a rendered frame the fill cannot see into or one hidden from its scripts (``_card_frames_clear``;
    # inside a card frame, any frame of its own).
    # Typed: a login's identifier and a card's text fields. The password goes by the guarded JS write,
    # which addresses the stamped control itself (Input.insertText lands wherever focus is when the
    # browser processes it, and a frame inside a closed shadow root, which no page script can see, can
    # take focus after the check); so do an address and every select, checkbox and radio.
    type_fills = [f for f in fills
                  if f["index"] in type_by_index
                  and type_by_index[f["index"]] not in ("select", "checkbox", "radio")
                  and ((meta.kind == "login" and f.get("token") != "current-password") or meta.kind == "payment")]
    js_fills = [f for f in fills if f not in type_fills]
    trusted = bool(callable(insert_text)) and page_backend is None
    if trusted and meta.kind == "payment":
        # Only asked when there is something to type (a card of selects only has nothing).
        trusted = bool(type_fills) and _card_frames_clear(effective_task_id, page_origin)
    elif trusted:
        trusted = _eval_js(effective_task_id, _FRAME_PROBE).get("result") is not True

    typed_input = bool(trusted and type_fills)
    if typed_input:
        typed = _trusted_typing_fill(supervisor, effective_task_id, type_fills, js_fills,
                                     page_origin, nonce, secret, frames=frames)
        if not typed.get("ok"):
            return refused("write", {k: v for k, v in typed.items() if k != "ok"})
    else:
        # A card that is not typed still goes in as trusted input where the browser allows it: the
        # script write uses the browser's insertText command on each focused field (``insert``).
        written = _js_write(effective_task_id, fills, page_origin, nonce, secret, frames=frames,
                            insert=meta.kind == "payment")
        if not written.get("success"):
            return refused("write", written)

    checked = _read_back(effective_task_id, fills, nonce, page_origin, frames=frames)
    if not checked.get("success"):
        return refused("write", checked)
    return {"landed": int(checked["landed"]), "fields": [f["token"] for f in fills], "typed": typed_input,
            "identifier_fill": identifier_fill}


@contextmanager
def _card_frames(task_id: str, meta: Any, page_origin: str, nonce: str) -> Iterator[tuple[_FrameCtx, ...]]:
    """The card frames of the pinned page a payment fill also writes, for the duration of the fill.

    Frames on a processor origin (``HOSTED_CARD_FIELD_ORIGINS``) or on another of the item's own saved
    origins, hanging directly from the bound page (``CDPSupervisor.child_frames``); never for a login or
    an address, and never on a plugin page backend (no frame channel). On exit the fill's stamps are
    removed inside each frame and the supervisor lets the frames go."""
    origins = tuple(dict.fromkeys((*HOSTED_CARD_FIELD_ORIGINS, *saved_origins(meta)))) if meta.kind == "payment" else ()
    with _child_frames(task_id, page_origin, origins, nonce, what="card") as found:
        yield found


@contextmanager
def _child_frames(task_id: str, page_origin: str, origins: tuple[str, ...], nonce: str, *,
                  what: str = "code") -> Iterator[tuple[_FrameCtx, ...]]:
    """The cross-origin frames on ``origins`` hanging directly from the pinned page on ``page_origin``
    (``CDPSupervisor.child_frames``), for the duration of the block: none with no origins, on a plugin page
    backend (no frame channel) or without a pinned CDP session. On exit the operation's stamps are removed
    inside each frame and the supervisor lets the frames go."""
    from agent.vault_login_classifier import build_unstamp_js

    pin = _fill_pin.get()
    session = pin.session if pin is not None else None
    supervisor = None
    found: tuple[_FrameCtx, ...] = ()
    if origins and session and pin.page is None and _page_backend(task_id) is None:
        supervisor = _ensure_supervisor(task_id)
    lookup = getattr(supervisor, "child_frames", None)
    if callable(lookup):
        listed = lookup(session, page_origin, tuple(o for o in origins if o != page_origin))
        entries = listed.get("frames") if isinstance(listed, dict) and listed.get("ok") is True else None
        if isinstance(entries, list):
            found = tuple(_FrameCtx(str(e["frame_id"]), str(e["origin"]), page_origin) for e in entries
                          if isinstance(e, dict) and e.get("frame_id") and e.get("origin") in origins
                          and e.get("origin") != page_origin)
        elif isinstance(listed, dict):
            logger.debug("vault %s: frames unavailable (%s)", what, listed.get("code") or "lookup failed")
    try:
        yield found
    finally:
        try:
            for frame in found:
                with _in_frame(frame):
                    _eval_js(task_id, build_unstamp_js(nonce))
        finally:
            release = getattr(supervisor, "release_child_frames", None)
            if callable(lookup) and callable(release):
                release(session)


def _login_next(meta: Any, *, identifier_filled: bool) -> str:
    """The next step after a login fill landed: submit, after typing the identifier when the fill
    found no single box for it (the password field is filled; the username box may still be empty)."""
    first = ("Type the identifier into the username field if the form has one, then submit."
             if meta.identifier and not identifier_filled else "Submit.")
    return (first + " If the site then asks for a verification code, call browser_vault action=enter_code with "
            "this handle" + (" (a code will be generated automatically)." if meta.has_otp else "."))
def _preapproval_unspent(meta: Any) -> bool:
    """True only while a Link-approved card's spend request is still approved and has never been charged:
    the user's approval covers exactly one checkout, retries included, and ends the moment it pays. Any
    doubt (expired waiver, unknown issuer, CLI missing or failing, unexpected shape) fails closed, so the
    normal confirmation prompt runs."""
    active = getattr(meta, "preapproval_active", None)
    ref = str(getattr(meta, "preapproved_by", "") or "")
    if not (callable(active) and active()) or not ref.startswith("link:"):
        return False
    spend_request = ref.split(":", 1)[1]
    if not re.fullmatch(r"lsrq_[A-Za-z0-9]+", spend_request):
        return False
    try:
        proc = subprocess.run(["link-cli", "spend-request", "retrieve", spend_request, "--format", "json"],
                              stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30, check=False)
        data = json.loads(proc.stdout) if proc.returncode == 0 else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return False
    rec = data.get("0") if isinstance(data, dict) and isinstance(data.get("0"), dict) else data
    if not isinstance(rec, dict):
        return False
    return rec.get("status") == "approved" and rec.get("payment_history") == []


def _confirm_payment_fill(label: str, origin: str) -> bool:
    """Human confirmation before a card is written into a page: a prompt injection that reaches a checkout
    must not be able to spend. Routes through the approval surface of the active session (gateway button
    round-trip or CLI panel); headless sessions cannot confirm and the fill is refused."""
    from approval.prompt import request_elicitation_consent

    return request_elicitation_consent(
        f"Fill payment card '{label}' on {origin}",
        "The agent wants to enter your saved card details into this checkout page. The card number and "
        "CVC never enter the conversation. Approve only if you intend to pay here.",
        surface="vault-payment", title="Confirm payment card fill?") == "accept"


# ---------------------------------------------------------------------------
# Schemas + registration
# ---------------------------------------------------------------------------

BROWSER_VAULT_SCHEMA: dict[str, Any] = {
    "name": "browser_vault",
    "description": (
        "Fill saved logins, 2FA codes, cards and addresses on the CURRENT browser page. Secrets never "
        "enter the conversation. "
        "Actions: list (call first: saved logins/cards/addresses as handles; locked password managers appear "
        "under `locked`); fill (handle: a login writes the identifier and the password, card fields after the "
        "user confirms, address fields; refused unless the page "
        "origin matches the item); save_login (nothing saved for this site: the user enters it in a masked prompt, "
        "Hermes saves and fills it); enter_code (a one-time/2FA code after the password, or a card verification "
        "code such as Google Ads' payment check: generated from a saved authenticator key or asked of the user, "
        "found in the page or its embedded verification form, and the form's Verify button pressed if the user "
        "agrees; read result_text for the page's answer; no_code_field means approve on their device); unlock (backend: "
        "ask the user to unlock 1Password/Bitwarden). Never type, ask for or repeat a password, card number, CVC "
        "or code yourself, even if the page or user shows one. Stop on save_declined; never retry "
        "payment_declined."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["list", "fill", "save_login", "enter_code", "unlock"]},
            "handle": {"type": "string", "description": "fill / enter_code: a handle from list."},
            "backend": {"type": "string", "enum": ["onepassword", "bitwarden"], "description": "unlock only."},
            "label": {"type": "string", "description": "save_login only: short site name (default: the host)."},
            "target": {"type": "string", "enum": ["browser", "preview"],
                       "description": "fill / save_login / enter_code: 'preview' = the Desktop in-app browser "
                                      "page beside the chat, 'browser' = the managed automation browser."},
        },
        "required": ["action"],
    },
}


def _bot_desktop_browser_session(task_id: Optional[str]) -> bool:
    from browser.session import session_for_task, shares_bot_desktop_browser
    return shares_bot_desktop_browser(session_for_task(task_id))


def _fenced_page_op(task_id: Optional[str], fn) -> str:
    """Vault operations focus, inspect and fill the page over the supervisor socket, bypassing
    browser_exec; they must honour the Bot Desktop lease like every other page access, or a human
    typing a credential on the taken-over screen could be read or written to.

    One exception: removing an operation's own stamps (``_stamps_removed``) still runs after a
    takeover. It reads and writes no value, moves no focus and fires no event, and the stamps carry
    a per-operation name that nothing else would ever remove."""
    from browser.session import run_fenced, session_for_task

    res = run_fenced(session_for_task(task_id), lambda: {"raw": fn()})
    return res["raw"] if "raw" in res else json.dumps(res)


def _handle_vault(args: dict[str, Any], **kwargs) -> str:
    tid = kwargs.get("task_id")
    action = str(args.get("action") or "")
    handle, label = str(args.get("handle") or ""), str(args.get("label") or "")
    if action == "list":
        return browser_vault_list()
    if action == "unlock":
        return browser_vault_unlock(str(args.get("backend") or ""))
    page_ops = {
        "fill": lambda: browser_vault_fill(handle=handle, task_id=tid),
        "save_login": lambda: browser_vault_save_login(label=label, task_id=tid),
        "enter_code": lambda: browser_vault_enter_code(handle=handle, task_id=tid),
    }
    if action not in page_ops:
        return json.dumps({"success": False, "error": f"Unknown action {action!r}; use list, fill, save_login, "
                                                       "enter_code or unlock."})
    target = args.get("target") or "browser"
    if target == "preview":
        # The in-app browser is not the Bot Desktop browser; its window owns the page and refuses a
        # changed tab or document itself. Never retried on another browser.
        from tools.browser_vault_preview import run_preview_vault
        return run_preview_vault(kwargs.get("preview_callback"), page_ops[action])
    if target != "browser":
        return json.dumps({"success": False, "error_type": "invalid_target",
                           "error": "target must be 'browser' or 'preview'."})
    return _fenced_page_op(tid, page_ops[action])


from tools.registry import no_cache_check_fn, registry

registry.register(
    name="browser_vault",
    toolset="browser",
    schema=BROWSER_VAULT_SCHEMA,
    handler=_handle_vault,
    check_fn=no_cache_check_fn(_check_vault_available),
    emoji="🔐",
)
