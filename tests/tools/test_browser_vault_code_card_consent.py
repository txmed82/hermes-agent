"""``browser_vault enter_code`` asks for the code and for pressing the form's own button in ONE card.

Live failure this pins (Google Ads "Confirm your payment method"): the code card never appeared, something
that was not a code went into the payments.google.com Code box ("Enter numbers only"), and the press of
Verify waited 60 s on a separate approval that reached only the phone. Now the button is found before the
user is asked, the code card carries its label (``submit_label``) and the answer carries the user's choice
(``submit``); an answer that is not a one-time code is never written; and the code is typed as trusted
input into a verification frame that holds only hidden helper frames of its own.

The fake supervisor is the one ``test_browser_vault_code_frames`` uses.
"""

from __future__ import annotations

import json
import logging
from contextlib import ExitStack
from typing import Any
from unittest.mock import patch

import pytest

from bots.desktop import runtime
from tests.bot_desktop_lease import reset_lease
from tests.tools.test_browser_vault_code_frames import ADS, CODE, PAYMENTS, _frame_scripts, _Sup

# What a client that cannot show the card used to hand back as the "code" (tui_gateway's not-shown refusal).
_REFUSAL = json.dumps({"success": False, "error": "No Hermes Desktop window is showing this chat, so its preview, "
                                                  "terminal and tour are out of reach."})


class _FramedSup(_Sup):
    """The payments frame holds ``helpers`` frames of its own; ``rendered`` says whether one has a box, and
    ``same_origin`` whether that one is a payments.google.com frame its scripts walk into (never "risky")."""

    def __init__(self, *a, helpers: int = 0, rendered: bool = False, same_origin: bool = False, **k):
        super().__init__(*a, **k)
        self.subframes = helpers
        self.rendered = rendered
        self.same_origin = same_origin

    def evaluate_frame(self, expression, *, session_id, frame_id):
        if "risky, seen" in expression:
            self.log.append(("frame", frame_id, expression))
            probe = {"risky": self.rendered and not self.same_origin, "seen": self.subframes,
                     "shown": 1 if self.rendered else 0}
            return {"ok": True, "result": probe, "document": 3}
        return super().evaluate_frame(expression, session_id=session_id, frame_id=frame_id)


@pytest.fixture(autouse=True)
def _fresh_lease(monkeypatch):
    reset_lease()
    monkeypatch.setattr(runtime, "published_env", lambda: {"DISPLAY": ":37"})
    yield
    reset_lease()


def _payments(**k) -> _FramedSup:
    return _FramedSup([], [{"frame_id": "P1", "origin": PAYMENTS, "oopif": True}], **k)


def _enter(sup, prompt, *, consent=None) -> str:
    from agent.vault_backends import unlock as unlock_mod
    from tools import browser_vault_tool

    unlock_mod.set_code_prompt_callback(prompt)
    try:
        with ExitStack() as stack:
            stack.enter_context(patch("agent.vault_backends.unlock.can_prompt_here", return_value=True))
            stack.enter_context(patch.object(browser_vault_tool, "_ensure_supervisor", return_value=sup))
            stack.enter_context(patch.object(browser_vault_tool, "_page_backend", return_value=None))
            stack.enter_context(patch.object(browser_vault_tool, "_bot_desktop_browser_session", return_value=False))
            stack.enter_context(patch.object(
                browser_vault_tool, "_confirm_code_submit",
                side_effect=consent or AssertionError("the code card already asked about the button")))
            stack.enter_context(patch.object(browser_vault_tool, "_TYPE_PER_KEY_DELAY_S", 0))
            stack.enter_context(patch.object(browser_vault_tool, "_CODE_RESULT_POLL_S", 0.01))
            stack.enter_context(patch.object(browser_vault_tool, "_CODE_RESULT_STABLE_S", 0.03))
            stack.enter_context(patch.object(browser_vault_tool, "_CODE_RESULT_WAIT_S", 0.5))
            stack.enter_context(patch.object(browser_vault_tool, "_CODE_SETTLE_S", 0.05))
            stack.enter_context(patch.object(browser_vault_tool, "_SUBMIT_ENABLE_WAIT_S", 0))
            return browser_vault_tool.browser_vault_enter_code("", task_id="t")
    finally:
        unlock_mod.set_code_prompt_callback(None)


def _card(answer: Any, asked: list):
    """A code card that can also ask about the button: records what it was shown, answers ``answer``."""
    def prompt(site, hint, submit_label=""):
        asked.append({"site": site, "hint": hint, "submit_label": submit_label})
        return answer
    return prompt


# ── one card for the code and the button ─────────────────────────────────────────────────────────────

def test_one_card_asks_for_the_code_and_verify_and_the_press_follows_it():
    from agent.vault_backends.unlock import CodeAnswer

    sup, asked = _payments(), []
    raw = _enter(sup, _card(CodeAnswer(CODE, True), asked))
    out = json.loads(raw)
    assert out["success"] is True, out
    # The card named the form's button before the code went in; no second consent card was raised.
    assert asked == [{"site": "ads.google.com", "hint": "The code box is in the payments.google.com form on this page.",
                      "submit_label": "Verify"}]
    assert sup.frame_typed == [("P1", CODE)] and out["typed"] is True
    assert sup.pressed == 1 and out["submitted"] is True and out["submit_button"] == "Verify"
    assert CODE not in raw


def test_unticking_verify_in_the_card_leaves_it_unpressed_without_another_card():
    from agent.vault_backends.unlock import CodeAnswer

    sup = _payments()
    out = json.loads(_enter(sup, _card(CodeAnswer(CODE, False), [])))
    assert out["success"] is True and sup.frame_typed == [("P1", CODE)]
    assert sup.pressed == 0 and out["submitted"] is False and out["submit_declined"] is True
    assert not any("const press = true" in e for e in _frame_scripts(sup))
    assert "chose not to press 'Verify'" in out["next"]


def test_a_button_that_changed_after_the_card_asked_is_not_pressed():
    from agent.vault_backends.unlock import CodeAnswer

    sup = _payments()

    def prompt(site, hint, submit_label=""):
        sup.button = {"found": True, "label": "Remove card", "enabled": True}  # the form changed under the card
        return CodeAnswer(CODE, True)

    out = json.loads(_enter(sup, prompt))
    assert out["success"] is True and sup.pressed == 0
    assert out["submitted"] is False and out["submit_error"] == "changed"
    assert not any("const press = true" in e for e in _frame_scripts(sup))


def test_a_card_that_cannot_ask_about_the_button_falls_back_to_the_consent_card():
    """An older app's card answers only the code: the session's consent card asks about Verify then."""
    sup, consents = _payments(), []
    out = json.loads(_enter(sup, lambda site, hint: CODE,
                            consent=lambda label, host: consents.append((label, host)) or True))
    assert consents == [("Verify", "payments.google.com")]
    assert sup.pressed == 1 and out["submitted"] is True


@pytest.mark.parametrize("agreed", [False, True])
def test_a_short_code_in_the_offered_button_label_never_comes_back(agreed):
    """The card's label is read before the code is known; a decline (or a button gone by press time) returns
    it, and a code too short to scrub that appears in it leaves only "Submit"."""
    from agent.vault_backends.unlock import CodeAnswer

    short = "407"
    sup = _payments()
    sup.frame_controls = [dict(_box, maxLength=3) for _box in sup.frame_controls]
    sup.button = {"found": True, "label": f"Verify {short}", "enabled": True}

    def prompt(site, hint, submit_label=""):
        if agreed:
            sup.button = {"found": False}  # gone once the code is in: the offered label is what comes back
        return CodeAnswer(short, agreed)

    raw = _enter(sup, prompt)
    out = json.loads(raw)
    assert out["success"] is True and out["submit_button"] == "Submit" and short not in raw


def test_no_button_means_the_card_is_not_asked_about_one():
    from agent.vault_backends.unlock import CodeAnswer

    sup, asked = _payments(), []
    sup.button = {"found": False}
    out = json.loads(_enter(sup, _card(CodeAnswer(CODE, True), asked)))
    assert out["success"] is True and asked[0]["submit_label"] == "" and sup.pressed == 0
    assert "submit_button" not in out


# ── only a one-time code is ever written ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("answer", [_REFUSAL, "Enter numbers only please", "1234567890123", "６０４２１７", "604_217"])
def test_an_answer_that_is_not_a_one_time_code_is_never_written(answer, caplog):
    sup = _payments()
    with caplog.at_level(logging.DEBUG):
        raw = _enter(sup, lambda site, hint: answer)
    out = json.loads(raw)
    assert (out["success"], out["error_type"]) == (False, "code_invalid")
    assert sup.frame_typed == [] and sup.page_typed == []
    assert not any("filled }" in e for e in _frame_scripts(sup))
    # The refusal and the logs describe the answer by its length and character classes, never its text.
    assert f"{len(answer)} characters" in out["error"]
    for text in (raw, caplog.text):
        assert answer not in text and "numbers only" not in text


@pytest.mark.parametrize("answer", ["604 217", "604-217", "(604) 217", "604.217", "ab12cd"])
def test_a_code_the_user_grouped_goes_in_without_the_grouping(answer):
    sup = _payments()
    out = json.loads(_enter(sup, lambda site, hint: answer, consent=lambda label, host: False))
    expected = "".join(ch for ch in answer if ch.isalnum())
    assert out["success"] is True and sup.frame_typed == [("P1", expected)]


def test_the_answer_is_logged_by_shape_only(caplog):
    sup = _payments()
    with caplog.at_level(logging.INFO, logger="tools.browser_vault_tool"):
        _enter(sup, lambda site, hint: CODE, consent=lambda label, host: False)
    assert "code card answered for ads.google.com: 6 characters (digits)" in caplog.text
    assert "typed=True" in caplog.text and CODE not in caplog.text


# ── trusted typing into the verification frame ─────────────────────────────────────────────────────────

def test_hidden_helper_frames_inside_the_code_frame_do_not_stop_trusted_typing():
    sup = _payments(helpers=2)
    out = json.loads(_enter(sup, lambda site, hint: CODE, consent=lambda label, host: False))
    assert out["success"] is True and out["typed"] is True and sup.frame_typed == [("P1", CODE)]


def test_a_rendered_frame_inside_the_code_frame_gets_the_insert_command_instead():
    sup = _payments(helpers=1, rendered=True)
    out = json.loads(_enter(sup, lambda site, hint: CODE, consent=lambda label, host: False))
    assert out["success"] is True and out["typed"] is False and sup.frame_typed == []


def test_a_rendered_same_origin_frame_inside_the_code_frame_gets_the_insert_command():
    """The scripts walk into a payments.google.com frame (so it is not "risky"), but rendered it can still
    take the focus between the focus check and the key."""
    sup = _payments(helpers=1, rendered=True, same_origin=True)
    out = json.loads(_enter(sup, lambda site, hint: CODE, consent=lambda label, host: False))
    assert out["success"] is True and out["typed"] is False and sup.frame_typed == []


def test_a_frame_the_browser_lists_but_the_scripts_do_not_see_gets_the_insert_command():
    sup = _payments(helpers=1)

    def frame_subframes(*, session_id, frame_id):  # one more than the frame's scripts counted
        return {"ok": True, "count": 2}

    sup.frame_subframes = frame_subframes
    out = json.loads(_enter(sup, lambda site, hint: CODE, consent=lambda label, host: False))
    assert out["success"] is True and out["typed"] is False and sup.frame_typed == []


def test_a_card_frame_still_needs_no_frames_at_all():
    """The relaxed rule is the code's: a card frame with a hidden helper frame is still written in-page."""
    from tools import browser_vault_tool

    sup = _payments(helpers=1)
    frame = browser_vault_tool._FrameCtx(frame_id="P1", origin=PAYMENTS, page_origin=ADS)
    with patch.object(browser_vault_tool, "_eval_js",
                      return_value={"success": True, "result": json.dumps({"risky": False, "seen": 1, "shown": 0})}):
        assert browser_vault_tool._card_frame_typing_clear("t", sup, "S1", frame) is False
        assert browser_vault_tool._card_frame_typing_clear("t", sup, "S1", frame, hidden_frames_ok=True) is True


def test_the_button_is_looked_up_from_the_box_the_code_will_go_to():
    """A stray one-character box elsewhere (another form, not adjacent) is not a split widget: the lookup starts
    from the code box itself, as the write will."""
    from agent.vault_login_classifier import ClassifiedLoginControl, LoginControl
    from tools.browser_vault_tool import _submit_probe_fills

    def box(index, form, max_length, score=50):
        return ClassifiedLoginControl(LoginControl(autocomplete="", form_index=form, index=index, label="", name="",
                                                   type="text", max_length=max_length), score, "one-time-code")

    stray_and_code = [box(0, 0, 1, score=40), box(5, 1, 1, score=40), box(7, 1, 6, score=100)]
    assert _submit_probe_fills(stray_and_code) == [{"index": 7}]
    split = [box(i, 2, 1, score=40) for i in range(3, 9)]
    assert _submit_probe_fills(split) == [{"index": 3}]
    assert _submit_probe_fills([]) == []
