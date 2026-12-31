"""``browser_vault enter_code`` reaches a code box in a cross-origin frame of the page: Google Ads' "Confirm
your payment method" (top page ads.google.com) renders its 6-digit Code box and Verify button in an
out-of-process frame of https://payments.google.com. Only a frame the page's origin vouches for
(``CODE_FRAME_ORIGINS``) is ever inspected or typed into; the code is typed as trusted input into the frame,
the form's Verify button is pressed only when the user agrees, and nothing the tool returns or logs carries
the code.

The supervisor is a fake shaped like ``CDPSupervisor`` (as in ``test_browser_vault_card_frames``): page
scripts and frame scripts are answered by kind, and every call is logged in order.
"""

from __future__ import annotations

import json
import logging
from contextlib import ExitStack
from typing import Any, Optional
from unittest.mock import patch

import pytest

from agent.vault_store import VaultItemMeta
from bots.desktop import runtime
from tests.bot_desktop_lease import reset_lease

ADS = "https://ads.google.com"
PAYMENTS = "https://payments.google.com"
EVIL = "https://evil.example"
CODE = "604217"  # synthetic

_CODE_BOX = [{"autocomplete": "", "formIndex": 0, "index": 0, "label": "Code", "name": "", "type": "text",
              "maxLength": 6}]
_SPLIT = [{"autocomplete": "", "formIndex": 0, "index": i, "label": "", "name": "", "type": "tel", "maxLength": 1}
          for i in range(6)]


def _guard(origin: str) -> str:
    return "(() => { \"use strict\"; if (window.location.origin !== " + json.dumps(origin) + ") "


class _Sup:
    """One tab on session S1, top page on ``top`` with ``page_controls``, and the child frames ``frames``
    (as ``child_frames`` returns them; the fake answers a lookup with every frame whose origin was asked
    for, unless ``ignore_asked``)."""

    def __init__(self, page_controls, frames, frame_controls=None, *, top=ADS):
        self.sid = "S1"
        self.top = top
        self.page_controls = page_controls
        self.frames = frames
        self.frame_controls = frame_controls if frame_controls is not None else _CODE_BOX
        self.log: list[tuple[str, Any, str]] = []
        self.frame_typed: list[tuple[str, str]] = []
        self.page_typed: list[str] = []
        self.lookups: list[tuple] = []
        self.released: list[str] = []
        self.subframes = 0
        self.ignore_asked = False
        self.button = {"found": True, "label": "Verify", "enabled": True}
        self.pressed = 0
        self.press_answer: Optional[dict] = None
        self.frame_text = "Confirm your payment method\nCode\nVerify"
        self.page_text = "Google Ads\nBilling"
        self.typing_area = False
        self.after_press = "That code didn't work. Try again.\n6\n0\n4\nYour code " + CODE + " was checked"

    def current_page_session(self):
        return self.sid

    def focus_page(self, origin, accept=None):
        return {"ok": True, "url": self.top + "/aw/billing/verification", "session_id": self.sid}

    # ── page ──
    def evaluate_runtime(self, expression, *, session_id=None, **kwargs):
        assert session_id == self.sid
        self.log.append(("page", None, expression))
        if "location.href" in expression:
            return {"ok": True, "result": self.top + "/aw/billing/verification", "document": 1}
        if "contenteditable" in expression:  # the textarea/editable-region probe of the sole-box rule
            return {"ok": True, "result": self.typing_area, "document": 1}
        if 'refused: "focus_lost"' in expression:
            index = int(expression.split('"index": ', 1)[1].split(",", 1)[0].rstrip("}]"))
            return {"ok": True, "result": {"focused": index}, "document": 1}
        if "reverted" in expression:
            return {"ok": True, "result": {"landed": expression.count('"index"'), "reverted": 0, "missing": []},
                    "document": 1}
        if "innerText" in expression:
            return {"ok": True, "result": {"text": self.page_text}, "document": 1}
        if "ok: true" in expression:
            return {"ok": True, "result": {"ok": True}, "document": 1}
        if "risky, seen" in expression:  # a rendered payments frame is one the page scripts cannot see into
            return {"ok": True, "result": {"risky": bool(self.frames), "seen": len(self.frames)}, "document": 1}
        if "unstamped" in expression:
            return {"ok": True, "result": {"unstamped": True}, "document": 1}
        if "filled }" in expression:
            return {"ok": True, "result": {"filled": expression.count('"index"')}, "document": 1}
        return {"ok": True, "result": json.dumps(self.page_controls), "document": 1}

    def page_frames(self, session_id):
        return {"ok": True, "main": "main", "frames": [{"id": f["frame_id"], "parent": "main", "origin": f["origin"],
                                                        "oopif": True} for f in self.frames]}

    def insert_text(self, text, *, session_id, document=None, **kwargs):
        self.page_typed.append(text)
        return {"ok": True}

    # ── frames ──
    def child_frames(self, session_id, page_origin, origins):
        assert session_id == self.sid
        self.lookups.append((page_origin, tuple(origins)))
        return {"ok": True, "frames": [f for f in self.frames if self.ignore_asked or f["origin"] in origins]}

    def release_child_frames(self, session_id):
        self.released.append(session_id)

    def evaluate_frame(self, expression, *, session_id, frame_id):
        assert session_id == self.sid
        self.log.append(("frame", frame_id, expression))
        if 'refused: "focus_lost"' in expression:
            index = int(expression.split('"index": ', 1)[1].split(",", 1)[0].rstrip("}]"))
            return {"ok": True, "result": {"focused": index}, "document": 3}
        if "risky, seen" in expression:
            return {"ok": True, "result": {"risky": False, "seen": 0}, "document": 3}
        if "const press = true" in expression:
            if self.press_answer is not None:
                return {"ok": True, "result": dict(self.press_answer), "document": 3}
            self.pressed += 1
            self.frame_text = self.after_press
            return {"ok": True, "result": {"pressed": True}, "document": 3}
        if "const press = false" in expression:
            return {"ok": True, "result": dict(self.button), "document": 3}
        if "innerText" in expression:
            return {"ok": True, "result": {"text": self.frame_text}, "document": 3}
        if "ok: true" in expression:
            return {"ok": True, "result": {"ok": True}, "document": 3}
        if "reverted" in expression:
            return {"ok": True, "result": {"landed": expression.count('"index"'), "reverted": 0, "missing": []},
                    "document": 3}
        if "unstamped" in expression:
            return {"ok": True, "result": {"unstamped": True}, "document": 3}
        if "filled }" in expression:
            return {"ok": True, "result": {"filled": expression.count('"index"')}, "document": 3}
        return {"ok": True, "result": json.dumps(self.frame_controls), "document": 3}

    def frame_subframes(self, *, session_id, frame_id):
        return {"ok": True, "count": self.subframes}

    def insert_text_frame(self, text, *, session_id, frame_id, document, page_origin):
        assert session_id == self.sid and document == 3 and page_origin == self.top
        self.frame_typed.append((frame_id, text))
        return {"ok": True}


@pytest.fixture(autouse=True)
def _fresh_lease(monkeypatch):
    reset_lease()
    monkeypatch.setattr(runtime, "published_env", lambda: {"DISPLAY": ":37"})
    yield
    reset_lease()


def _enter(sup, *, answer: str = CODE, submit: Optional[bool] = True, handle: str = "", registered=None,
           prompts=None, consents=None):
    from agent.vault_backends import unlock as unlock_mod
    from tools import browser_vault_tool

    asked = prompts if prompts is not None else []
    agreed = consents if consents is not None else []

    def consent(label, host):
        agreed.append((label, host))
        return bool(submit)

    unlock_mod.set_code_prompt_callback(lambda site, hint: asked.append((site, hint)) or answer)
    try:
        with ExitStack() as stack:
            stack.enter_context(patch("agent.vault_backends.unlock.can_prompt_here", return_value=True))
            stack.enter_context(patch.object(browser_vault_tool, "_ensure_supervisor", return_value=sup))
            stack.enter_context(patch.object(browser_vault_tool, "_page_backend", return_value=None))
            stack.enter_context(patch.object(browser_vault_tool, "_bot_desktop_browser_session", return_value=False))
            stack.enter_context(patch.object(browser_vault_tool, "_confirm_code_submit", side_effect=consent))
            stack.enter_context(patch.object(browser_vault_tool, "_TYPE_PER_KEY_DELAY_S", 0))
            stack.enter_context(patch.object(browser_vault_tool, "_CODE_RESULT_POLL_S", 0.01))
            stack.enter_context(patch.object(browser_vault_tool, "_CODE_RESULT_STABLE_S", 0.03))
            stack.enter_context(patch.object(browser_vault_tool, "_CODE_RESULT_WAIT_S", 0.5))
            stack.enter_context(patch.object(browser_vault_tool, "_CODE_SETTLE_S", 0.05))
            stack.enter_context(patch.object(browser_vault_tool, "_SUBMIT_ENABLE_WAIT_S", 0))
            if registered is not None:
                stack.enter_context(patch("agent.redact.register_vault_redaction_value",
                                          side_effect=lambda v: registered.append((len(sup.log), v))))
            raw = browser_vault_tool.browser_vault_enter_code(handle, task_id="t")
    finally:
        unlock_mod.set_code_prompt_callback(None)
    return raw


def _frame_scripts(sup, frame_id=None):
    return [e for where, fid, e in sup.log if where == "frame" and (frame_id is None or fid == frame_id)]


# ── the origin rule ──────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("top, expected", [
    ("https://ads.google.com", (PAYMENTS,)),
    ("https://pay.google.com", (PAYMENTS,)),
    ("https://google.com", (PAYMENTS,)),
    ("https://payments.google.com", ()),       # its own frames are part of the page
    ("http://ads.google.com", ()),             # not https
    ("https://ads.google.com:8443", ()),       # not the default port
    ("https://evil-google.com", ()),
    ("https://ads.google.com.evil.example", ()),
    ("https://shop.example", ()),
])
def test_code_frame_origins_are_tied_to_the_top_origin(top, expected):
    from tools.browser_vault_tool import code_frame_origins

    assert code_frame_origins(top) == expected


def test_a_saved_login_also_vouches_for_its_other_saved_origins():
    from tools.browser_vault_tool import code_frame_origins

    login = VaultItemMeta(id="l", kind="login", label="x", origin="https://shop.example", created_at="2026-01-01T00:00:00Z",
                          allowed_origins=("https://shop.example", "https://auth.shop.example"))
    card = VaultItemMeta(id="c", kind="payment", label="x", origin="https://shop.example", created_at="2026-01-01T00:00:00Z",
                         allowed_origins=("https://shop.example", "https://auth.shop.example"))
    assert code_frame_origins("https://shop.example", login) == ("https://auth.shop.example",)
    assert code_frame_origins("https://shop.example", card) == ()


# ── a code box in the payments frame ──────────────────────────────────────────────────────────────────────

def test_the_google_payments_code_box_gets_the_code_typed_and_verify_pressed_on_consent():
    sup = _Sup([], [{"frame_id": "P1", "origin": PAYMENTS, "oopif": True}])
    prompts, consents = [], []
    raw = _enter(sup, prompts=prompts, consents=consents)
    out = json.loads(raw)
    assert out["success"] is True, out
    assert out["frame"] == PAYMENTS and out["origin"] == ADS and out["source"] == "user"
    assert out["typed"] is True and out["filled_fields"] == 1
    assert sup.frame_typed == [("P1", CODE)] and sup.page_typed == []
    # The lookup asked for the payments origin only, and every frame script asserts the frame's origin.
    assert sup.lookups == [(ADS, (PAYMENTS,))]
    assert _frame_scripts(sup) and all(e.startswith(_guard(PAYMENTS)) for e in _frame_scripts(sup))
    # The masked prompt names the top page's site; the user agreed to Verify, which was pressed once.
    assert prompts and prompts[0][0] == "ads.google.com" and "payments.google.com" in prompts[0][1]
    assert consents == [("Verify", "payments.google.com")]
    assert sup.pressed == 1 and out["submitted"] is True and out["submit_button"] == "Verify"
    # The page's own answer comes back; the code never does.
    assert out["result_text"].startswith("That code didn't work. Try again.")
    assert CODE not in raw and "[REDACTED]" in out["result_text"]
    # Stamps removed in the frame and the frames let go.
    assert any("unstamped" in e for e in _frame_scripts(sup, "P1"))
    assert sup.released == ["S1"]


def test_verify_is_not_pressed_without_consent():
    sup = _Sup([], [{"frame_id": "P1", "origin": PAYMENTS, "oopif": True}])
    out = json.loads(_enter(sup, submit=False))
    assert out["success"] is True and sup.frame_typed == [("P1", CODE)]
    assert sup.pressed == 0 and out["submitted"] is False and out["submit_button"] == "Verify"
    assert not any("const press = true" in e for e in _frame_scripts(sup))
    assert "was not pressed" in out["next"] and "declined, or no approval card" in out["next"]


def test_split_six_boxes_in_the_frame_get_one_digit_each():
    sup = _Sup([], [{"frame_id": "P1", "origin": PAYMENTS, "oopif": True}], frame_controls=_SPLIT)
    # A widget that draws the typed digits: alone on a line, or beside a word.
    sup.after_press = "That code didn't work.\n6\n04\nDigit 1: 6\nReference 839201"
    raw = _enter(sup, answer="604 217")
    out = json.loads(raw)
    assert out["success"] is True and out["filled_fields"] == 6, out
    assert sup.frame_typed == [("P1", ch) for ch in CODE]
    assert CODE not in raw
    assert out["result_text"].split(" / ") == ["That code didn't work.", "Digit #: #", "Reference 839201"]


def test_a_frame_holding_its_own_frame_gets_the_in_page_insert_instead_of_keys():
    sup = _Sup([], [{"frame_id": "P1", "origin": PAYMENTS, "oopif": True}])
    sup.subframes = 1  # a frame inside the payments frame could take the focus between check and key
    out = json.loads(_enter(sup, submit=False))
    assert out["success"] is True and out["typed"] is False
    assert sup.frame_typed == []
    writes = [e for e in _frame_scripts(sup, "P1") if CODE in e]
    assert writes and all(e.startswith(_guard(PAYMENTS)) and "const insert = true" in e for e in writes)


def test_a_code_box_on_the_page_itself_wins_and_no_frame_is_looked_up():
    strict_box = [{"autocomplete": "one-time-code", "formIndex": 0, "index": 0, "label": "Verification code",
                   "name": "otp", "type": "text"}]
    sup = _Sup(strict_box, [{"frame_id": "P1", "origin": PAYMENTS, "oopif": True}])
    out = json.loads(_enter(sup, submit=False))
    assert out["success"] is True and "frame" not in out
    assert sup.lookups == [] and _frame_scripts(sup) == []


def test_the_code_is_registered_for_redaction_before_it_reaches_the_frame():
    sup = _Sup([], [{"frame_id": "P1", "origin": PAYMENTS, "oopif": True}])
    registered: list[tuple[int, str]] = []
    assert json.loads(_enter(sup, registered=registered, submit=False))["success"] is True
    first_write = next(i for i, (_w, _f, e) in enumerate(sup.log) if "focus_lost" in e)
    assert registered and registered[0] == (registered[0][0], CODE) and registered[0][0] <= first_write


# ── origin rejection ─────────────────────────────────────────────────────────────────────────────────────

def test_a_frame_on_an_unrelated_origin_is_never_inspected_or_typed_into():
    """ads.google.com embeds a code box on a third-party origin: the lookup never asks for it, and nobody
    is asked for a code."""
    sup = _Sup([], [{"frame_id": "E1", "origin": EVIL, "oopif": True}])
    prompts: list = []
    out = json.loads(_enter(sup, prompts=prompts))
    assert out["success"] is False and out["error_type"] == "no_code_field"
    assert sup.lookups == [(ADS, (PAYMENTS,))]
    assert _frame_scripts(sup) == [] and sup.frame_typed == [] and prompts == []


def test_a_frame_the_lookup_returns_on_an_origin_it_was_not_asked_for_is_dropped():
    """Defence in depth: even a lookup that answers with another origin's frame gets nothing sent there."""
    sup = _Sup([], [{"frame_id": "E1", "origin": EVIL, "oopif": True}])
    sup.ignore_asked = True
    out = json.loads(_enter(sup))
    assert out["error_type"] == "no_code_field"
    assert _frame_scripts(sup) == [] and sup.frame_typed == []


def test_a_payments_frame_on_a_page_google_does_not_own_is_ignored():
    sup = _Sup([], [{"frame_id": "P1", "origin": PAYMENTS, "oopif": True}], top="https://shop.example")
    prompts: list = []
    out = json.loads(_enter(sup, prompts=prompts))
    assert out["error_type"] == "no_code_field"
    assert sup.lookups == [] and _frame_scripts(sup) == [] and prompts == []


# ── no secret in any output ───────────────────────────────────────────────────────────────────────────────

def test_the_code_is_in_no_result_and_no_log(caplog):
    caplog.set_level(logging.DEBUG)
    sup = _Sup([], [{"frame_id": "P1", "origin": PAYMENTS, "oopif": True}], frame_controls=_SPLIT)
    raws = [_enter(sup, answer=CODE)]
    sup2 = _Sup([], [{"frame_id": "P1", "origin": PAYMENTS, "oopif": True}])
    sup2.after_press = "Wrong code " + CODE
    raws.append(_enter(sup2, answer=CODE))
    for raw in raws:
        assert CODE not in raw
    assert CODE not in caplog.text


def test_a_card_handle_does_not_bind_the_code_to_the_cards_sites():
    """The agent passed the Google Ads card's handle: a card has no code to mint, so the user is asked as
    without a handle (the payments frame still needs a Google top page)."""
    from tools import browser_vault_tool

    card = VaultItemMeta(id="vault_card", kind="payment", label="Card", origin=ADS, created_at="2026-01-01T00:00:00Z",
                         allowed_origins=(ADS, PAYMENTS))

    class _B:
        name = "local"

        def get_meta(self, handle):
            return card

    sup = _Sup([], [{"frame_id": "P1", "origin": PAYMENTS, "oopif": True}])
    with patch("agent.vault_backends.backend_for_handle", return_value=_B()), \
            patch.object(browser_vault_tool, "_bound_page_origin", side_effect=AssertionError("no card binding")):
        out = json.loads(_enter(sup, handle="vault_card", submit=False))
    assert out["success"] is True and out["source"] == "user" and out["frame"] == PAYMENTS


# ── review hardening ─────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("echo", ["604-217", "604 217", "604/217", "604:217", "(604) 217", "6 0 4 2 1 7", "604.217"])
def test_a_code_the_page_echoes_in_any_grouping_is_still_scrubbed(echo):
    sup = _Sup([], [{"frame_id": "P1", "origin": PAYMENTS, "oopif": True}])
    sup.after_press = "We checked " + echo + " for you"
    raw = _enter(sup)
    out = json.loads(raw)
    assert out["submitted"] is True and "[REDACTED]" in out["result_text"]
    assert echo not in raw and CODE not in raw and "604" not in raw and "217" not in raw


def test_a_submit_label_that_carries_the_code_never_returns_it():
    sup = _Sup([], [{"frame_id": "P1", "origin": PAYMENTS, "oopif": True}])
    sup.button = {"found": True, "label": "Verify 604 217", "enabled": True}
    consents: list = []
    raw = _enter(sup, consents=consents)
    out = json.loads(raw)
    assert out["submit_button"] == "Verify [REDACTED]" and consents == [("Verify [REDACTED]", "payments.google.com")]
    assert "604 217" not in raw and CODE not in raw
    # The press still checks the label the page showed (inside the page only).
    press = [e for e in _frame_scripts(sup) if "const press = true" in e]
    assert press and 'const agreed = "Verify 604 217"' in press[0]


def test_a_split_widget_that_took_only_some_digits_is_a_failure_and_is_never_submitted():
    sup = _Sup([], [{"frame_id": "P1", "origin": PAYMENTS, "oopif": True}], frame_controls=_SPLIT)
    sup.subframes = 1  # the in-page write, whose count says how many boxes took a digit
    real = sup.evaluate_frame

    def five_of_six(expression, **kw):
        out = real(expression, **kw)
        if "filled }" in expression and "const insert = true" in expression:
            return {"ok": True, "result": {"filled": 5}, "document": 3}
        return out

    sup.evaluate_frame = five_of_six
    consents: list = []
    raw = _enter(sup, consents=consents)
    out = json.loads(raw)
    assert out["success"] is False and out["error_type"] == "fill_incomplete" and out["filled_fields"] == 5
    assert consents == [] and sup.pressed == 0 and CODE not in raw


def test_a_loose_match_on_the_page_never_hides_a_real_code_box_in_the_frame():
    """The page has a box labelled just "Code" (a loose match); the payments frame has a box the page
    declares a verification code: the frame's box gets the code."""
    page_box = [{"autocomplete": "", "formIndex": 0, "index": 0, "label": "Code", "name": "", "type": "text"}]
    frame_box = [{"autocomplete": "one-time-code", "formIndex": 0, "index": 0, "label": "Verification code",
                  "name": "otp", "type": "text"}]
    sup = _Sup(page_box, [{"frame_id": "P1", "origin": PAYMENTS, "oopif": True}], frame_controls=frame_box)
    out = json.loads(_enter(sup, submit=False))
    assert out["success"] is True and out["frame"] == PAYMENTS
    assert sup.frame_typed == [("P1", CODE)] and sup.page_typed == []


def test_a_loose_match_on_the_top_page_is_used_only_when_it_is_the_pages_one_text_box():
    """The top page gets strict matches first: a box labelled just "Code" there loses to the payments frame's
    loose box. Alone on the page (a page that is only a code step, as Google's "Verify it's you" window) it
    gets the code; beside any other text box it is no code field. A per-digit widget on the top page never is."""
    page_box = [{"autocomplete": "", "formIndex": 0, "index": 0, "label": "Code", "name": "", "type": "text"}]
    sup = _Sup(page_box, [{"frame_id": "P1", "origin": PAYMENTS, "oopif": True}])
    out = json.loads(_enter(sup, submit=False))
    assert out["success"] is True and out["frame"] == PAYMENTS and sup.frame_typed == [("P1", CODE)]
    assert sup.page_typed == [] and not any(CODE in e for w, _f, e in sup.log if w == "page")
    alone = _Sup(page_box, [])
    alone.page_text = "Verify it's you\nEnter the 6-digit code Google just sent to your phone\nNext"
    out = json.loads(_enter(alone, submit=False))
    assert out["success"] is True and "frame" not in out and alone.page_typed == [CODE]
    message = _Sup(page_box, [])  # the same page with a message textarea is more than a code step
    message.page_text, message.typing_area = alone.page_text, True
    assert json.loads(_enter(message))["error_type"] == "no_code_field" and message.page_typed == []
    redeem = _Sup(page_box, [])
    redeem.page_text = "Redeem your code\nEnter the code on your card\nRedeem"  # says no code was sent
    assert json.loads(_enter(redeem))["error_type"] == "no_code_field" and redeem.page_typed == []
    email = {"autocomplete": "", "formIndex": 0, "index": 1, "label": "Email", "name": "email", "type": "email"}
    widget = [{"autocomplete": "", "formIndex": 0, "index": i, "label": "", "name": "", "type": "tel", "maxLength": 1}
              for i in range(6)]
    for controls in (page_box + [email], widget):
        busy = _Sup(controls, [])
        busy.page_text = alone.page_text
        prompts: list = []
        assert json.loads(_enter(busy, prompts=prompts))["error_type"] == "no_code_field" and prompts == []
        assert busy.page_typed == []


def test_a_digit_widget_whose_box_count_is_not_the_codes_length_gets_nothing():
    sup = _Sup([], [{"frame_id": "P1", "origin": PAYMENTS, "oopif": True}], frame_controls=_SPLIT)
    raw = _enter(sup, answer="60421")
    out = json.loads(raw)
    assert out["success"] is False and out["error_type"] == "code_length_mismatch"
    assert sup.frame_typed == [] and not any("60421" in e for e in _frame_scripts(sup)) and "60421" not in raw


def test_a_disabled_verify_button_is_not_offered_and_not_reported_as_a_decline():
    sup = _Sup([], [{"frame_id": "P1", "origin": PAYMENTS, "oopif": True}])
    sup.button = {"found": True, "label": "Verify", "enabled": False}
    consents: list = []
    out = json.loads(_enter(sup, consents=consents))
    assert out["success"] is True and consents == [] and sup.pressed == 0
    assert out["submitted"] is False and out["submit_error"] == "button_disabled"
    assert "could not be pressed" in out["next"]


def test_a_button_whose_label_changed_after_consent_is_not_pressed():
    sup = _Sup([], [{"frame_id": "P1", "origin": PAYMENTS, "oopif": True}])
    sup.press_answer = {"pressed": False, "reason": "changed"}
    out = json.loads(_enter(sup))
    assert out["submitted"] is False and out["submit_error"] == "changed" and sup.pressed == 0
    press = [e for e in _frame_scripts(sup) if "const press = true" in e]
    assert press and all('const agreed = "Verify"' in e for e in press)


def test_the_press_is_a_write_a_human_taking_the_screen_refuses_it():
    from tools import browser_vault_tool

    sup = _Sup([], [{"frame_id": "P1", "origin": PAYMENTS, "oopif": True}])
    taken = {"now": False}
    with patch.object(browser_vault_tool, "_human_lease_refusal",
                      side_effect=lambda t: {"success": False, "error_type": "human_has_control",
                                             "error": "A human has the screen."} if taken["now"] else None):
        def consent_then_takeover(label, host):
            taken["now"] = True
            return True
        with patch.object(browser_vault_tool, "_confirm_code_submit", side_effect=consent_then_takeover):
            out = json.loads(_enter_raw(sup))
    assert out["success"] is True and sup.frame_typed == [("P1", CODE)]
    assert out["submitted"] is False and out["submit_error"] == "human_has_control"
    assert not any("const press = true" in e for e in _frame_scripts(sup))


def test_every_secret_frame_script_follows_a_check_of_the_page_embedding_it():
    sup = _Sup([], [{"frame_id": "P1", "origin": PAYMENTS, "oopif": True}], frame_controls=_SPLIT)
    sup.subframes = 1  # the in-page write: the code travels inside frame scripts
    assert json.loads(_enter(sup))["success"] is True
    secret_at = [i for i, (where, _f, e) in enumerate(sup.log)
                 if where == "frame" and ('"value": "6"' in e or "const press = true" in e)]
    assert secret_at
    for i in secret_at:
        where, _fid, previous = sup.log[i - 1]
        assert where == "page" and "ok: true" in previous and json.dumps(ADS) in previous


def test_a_code_box_on_a_page_with_no_frame_is_typed_as_trusted_input():
    strict_box = [{"autocomplete": "one-time-code", "formIndex": 0, "index": 0, "label": "Verification code",
                   "name": "otp", "type": "text"}]
    sup = _Sup(strict_box, [])
    out = json.loads(_enter(sup, submit=False))
    assert out["success"] is True and out["typed"] is True
    assert sup.page_typed == [CODE] and sup.lookups == []


def _enter_raw(sup, answer=CODE):
    """``_enter`` without its own ``_confirm_code_submit`` patch (the caller patches it)."""
    from agent.vault_backends import unlock as unlock_mod
    from tools import browser_vault_tool

    unlock_mod.set_code_prompt_callback(lambda site, hint: answer)
    try:
        with ExitStack() as stack:
            stack.enter_context(patch("agent.vault_backends.unlock.can_prompt_here", return_value=True))
            stack.enter_context(patch.object(browser_vault_tool, "_ensure_supervisor", return_value=sup))
            stack.enter_context(patch.object(browser_vault_tool, "_page_backend", return_value=None))
            stack.enter_context(patch.object(browser_vault_tool, "_bot_desktop_browser_session", return_value=False))
            stack.enter_context(patch.object(browser_vault_tool, "_CODE_RESULT_POLL_S", 0.01))
            stack.enter_context(patch.object(browser_vault_tool, "_CODE_RESULT_STABLE_S", 0.03))
            stack.enter_context(patch.object(browser_vault_tool, "_CODE_RESULT_WAIT_S", 0.3))
            stack.enter_context(patch.object(browser_vault_tool, "_CODE_SETTLE_S", 0.05))
            return browser_vault_tool.browser_vault_enter_code("", task_id="t")
    finally:
        unlock_mod.set_code_prompt_callback(None)


def test_a_numeric_answer_that_is_not_part_of_the_code_is_kept():
    sup = _Sup([], [{"frame_id": "P1", "origin": PAYMENTS, "oopif": True}])
    sup.after_press = "Verified. Reference:\n839-201\n604"
    out = json.loads(_enter(sup))
    parts = out["result_text"].split(" / ")
    assert "839-201" in parts and "604" not in parts  # a piece of the code alone on a line is dropped


def test_a_press_the_page_refused_without_a_reason_is_press_refused_not_a_decline():
    sup = _Sup([], [{"frame_id": "P1", "origin": PAYMENTS, "oopif": True}])
    sup.press_answer = {"pressed": False}
    out = json.loads(_enter(sup))
    assert out["submitted"] is False and out["submit_error"] == "press_refused"
    assert "could not be pressed" in out["next"]


def test_code_frame_rules_must_stay_in_the_regex_subset_javascript_reads_alike():
    import re as _re

    from tools.browser_vault_tool import CODE_FRAME_ORIGINS, _check_portable

    _check_portable(CODE_FRAME_ORIGINS)
    for bad in (r"(?P<host>ads)\.google\.com", r"(?i)google\.com", r"\Agoogle\.com\Z", r"ads\.google\.com(?=x)"):
        with pytest.raises(ValueError, match="portable subset"):
            _check_portable(((_re.compile(bad), (PAYMENTS,)),))


def test_a_code_that_does_not_fit_its_box_is_not_cut():
    short = [{"autocomplete": "", "formIndex": 0, "index": 0, "label": "Code", "name": "", "type": "text", "maxLength": 4}]
    sup = _Sup([], [{"frame_id": "P1", "origin": PAYMENTS, "oopif": True}], frame_controls=short)
    raw = _enter(sup)
    out = json.loads(raw)
    assert out["success"] is False and out["error_type"] == "code_length_mismatch" and "4 characters" in out["error"]
    assert sup.frame_typed == [] and CODE not in raw


def test_the_result_text_cap_cuts_at_a_whole_line():
    sup = _Sup([], [{"frame_id": "P1", "origin": PAYMENTS, "oopif": True}])
    sup.after_press = "\n".join(f"Line {i} mentions {CODE} again and again" for i in range(40))
    out = json.loads(_enter(sup))
    text = out["result_text"]
    assert len(text) <= 400 and text.count("[REDACTED]") == len(text.split(" / "))
    assert all(part.endswith("again and again") for part in text.split(" / "))


def test_a_single_line_longer_than_the_cap_is_never_cut_inside_a_redaction_mark():
    from tools.browser_vault_tool import _RESULT_TEXT_MAX

    sup = _Sup([], [{"frame_id": "P1", "origin": PAYMENTS, "oopif": True}])
    sup.after_press = "x" * (_RESULT_TEXT_MAX - 6) + CODE + " tail"
    text = json.loads(_enter(sup))["result_text"]
    assert len(text) <= _RESULT_TEXT_MAX and "[REDAC" not in text and not text.endswith("[")


def test_a_short_code_returns_no_page_text_at_all():
    sup = _Sup([], [{"frame_id": "P1", "origin": PAYMENTS, "oopif": True}])
    sup.button = {"found": True, "label": "Verify 42", "enabled": True}
    sup.after_press = "Code 42 accepted, ref 4 2"
    raw = _enter(sup, answer="42")
    out = json.loads(raw)
    assert out["success"] is True and "result_text" not in out
    assert out["submit_button"] == "Submit" and "42" not in raw


def test_a_saved_logins_tab_probe_knows_its_other_saved_origins():
    from tools import browser_vault_tool

    login = VaultItemMeta(id="l", kind="login", label="x", origin="https://shop.example",
                          created_at="2026-01-01T00:00:00Z", allowed_origins=("https://shop.example", "https://auth.shop.example"))
    probe = browser_vault_tool._code_tab_probe(login)
    assert json.dumps("https://auth.shop.example")[1:-1] in probe and "shop\\\\.example" in probe
    assert browser_vault_tool._code_tab_probe() == browser_vault_tool._TAB_PROBES["otp"]
    seen = {}

    class _B:
        name = "local"

        def get_meta(self, handle):
            return login

    def focus(task_id, origins, kind, *, probe=None):
        seen["probe"] = probe


    with patch("agent.vault_backends.backend_for_handle", return_value=_B()), \
            patch.object(browser_vault_tool, "_focus_bound_origin", side_effect=focus), \
            patch.object(browser_vault_tool, "_current_page_check", return_value=None):
        browser_vault_tool.browser_vault_enter_code("l", task_id="t")
    assert seen["probe"] == probe


def test_a_short_code_keeps_a_label_that_does_not_carry_it():
    sup = _Sup([], [{"frame_id": "P1", "origin": PAYMENTS, "oopif": True}])
    out = json.loads(_enter(sup, answer="42"))
    assert out["submit_button"] == "Verify" and "result_text" not in out


def test_a_code_typed_with_any_grouping_is_entered_as_its_characters():
    sup = _Sup([], [{"frame_id": "P1", "origin": PAYMENTS, "oopif": True}])
    out = json.loads(_enter(sup, answer=" 604.217 ", submit=False))
    assert out["success"] is True and sup.frame_typed == [("P1", CODE)]


def test_each_look_for_the_submit_button_clears_the_stamp_of_the_last_one():
    from agent.vault_login_classifier import build_code_submit_js

    js = build_code_submit_js([{"index": 0}], "n1", expected_origin=PAYMENTS)
    clear = js.index("forEach((b) => b.removeAttribute(slot))")
    assert clear < js.index('pick.setAttribute(slot, "submit")')
