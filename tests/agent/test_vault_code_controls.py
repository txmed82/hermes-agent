"""``enter_code``'s code-box classifier and its tab probe for a code form in a cross-origin frame.

``classify_code_controls`` keeps every box ``classify_otp_controls`` takes and only then falls back to a
box labelled just "Code"/"PIN" (Google Payments' "Confirm your payment method") or an unlabelled per-digit
widget; the probe that picks the tab recognises a rendered frame on an origin the tab's own origin vouches
for (``CODE_FRAME_ORIGINS``). The probe runs in node against the synthetic DOM of ``test_vault_fill_scripts``.
"""

from __future__ import annotations

import json

import pytest

from agent.vault_login_classifier import (LoginControl, classify_code_controls, classify_otp_controls,
                                          classify_sole_code_box)
from tests.agent.test_vault_fill_scripts import NODE, _run


def _box(index, label="", name="", *, type_="text", max_length=None, form=0, autocomplete=""):
    return LoginControl(autocomplete, form, index, label, name, type_, max_length)


class TestClassifyCodeControls:
    def test_a_box_labelled_just_code_is_a_code_box(self):
        found = classify_code_controls([_box(0, "Search", "q"), _box(1, "Code", max_length=6)])
        assert [c.control.index for c in found] == [1]
        assert classify_otp_controls([_box(1, "Code", max_length=6)]) == []  # the login rule is unchanged

    @pytest.mark.parametrize("label", ["Promo code", "Coupon code", "ZIP code", "Postal code", "Country code",
                                       "Gift card PIN", "Card security code", "Referral code", "Discount code",
                                       "Sort code", "SWIFT code", "Search by code", "Error code", "Account code",
                                       "CVC code"])
    def test_codes_that_are_not_one_time_codes_are_never_taken(self, label):
        assert classify_code_controls([_box(0, label)]) == []

    def test_a_verification_code_for_a_card_is_still_a_code_box(self):
        found = classify_code_controls([_box(0, "Verification code for card ending 1234")])
        assert [c.control.index for c in found] == [0]

    def test_a_security_code_beside_card_fields_is_the_cvc_not_a_code_box(self):
        checkout = [_box(0, "Card number", autocomplete="cc-number"), _box(1, "Security code", "security_code")]
        assert classify_code_controls(checkout) == []
        # Without card fields it is the site's emailed security code.
        assert [c.control.index for c in classify_code_controls([_box(1, "Security code", "security_code")])] == [1]
        # A page that declares the box one-time-code is believed.
        declared = [_box(0, "Card number", autocomplete="cc-number"),
                    _box(1, "Security code", autocomplete="one-time-code")]
        assert [c.control.index for c in classify_code_controls(declared)] == [1]

    def test_loose_false_returns_only_the_strict_matches(self):
        assert classify_code_controls([_box(0, "Code")], loose=False) == []
        assert classify_code_controls([_box(i, max_length=1) for i in range(6)], loose=False) == []
        assert len(classify_code_controls([_box(0, "Verification code")], loose=False)) == 1

    def test_an_explicit_one_time_code_box_wins_over_the_fallbacks(self):
        found = classify_code_controls([_box(0, "Code"), _box(1, "Verification code")])
        assert [(c.control.index, c.score) for c in found] == [(1, 70)]

    def test_an_unlabelled_six_box_widget_is_taken_whole(self):
        boxes = [_box(i, type_="tel", max_length=1) for i in range(3, 9)]
        found = classify_code_controls([_box(0, "Email", "email", type_="email")] + boxes)
        assert [c.control.index for c in found] == list(range(3, 9))

    def test_digit_boxes_that_only_say_which_box_they_are_are_the_widget(self):
        boxes = [_box(i, f"Digit {i + 1} of 6", f"d{i}", type_="tel", max_length=1) for i in range(6)]
        assert [c.control.index for c in classify_code_controls(boxes)] == list(range(6))

    @pytest.mark.parametrize("boxes", [
        [_box(i, label, max_length=1) for i, label in enumerate("DDMMYYYY")],  # a date, one box per character
        [_box(i, max_length=1) for i in range(3)],                      # too few
        [_box(i * 2, max_length=1) for i in range(6)],                  # not adjacent
        [_box(i, max_length=1, form=i % 2) for i in range(6)],          # two forms
        [_box(i, max_length=1, type_="password") for i in range(6)],    # not text-like
    ])
    def test_anything_looser_than_the_widget_is_not_taken(self, boxes):
        assert classify_code_controls(boxes) == []


class TestClassifySoleCodeBox:
    """A top page that is only a code step: Google's "Verify it's you" window (accounts.google.com, opened as
    a popup by "Confirm it's you") has one tel box labelled "Enter the code" beside a "G-" prefix, which the
    strict rule does not take."""

    SENT = "Verify it's you\nEnter the 6-digit code Google just sent to your previous recovery phone\nG-\nNext"

    @pytest.mark.parametrize("box", [
        _box(0, "Enter the code", "Pin idvPin", type_="tel"),
        _box(0, "", "idvPreregisteredPhonePin idvPreregisteredPhonePin", type_="tel"),  # the name alone, camelCase
        _box(0, "Enter code", type_="number"),
        _box(0, "PIN"),
        _box(0, "idvPin", type_="tel"),  # a camelCase label
        # Run-together names the strict rule takes once split ("sms Code", "otp Pin", "verification Pin").
        _box(0, "", "smsCode", type_="tel"), _box(0, "", "otpPin", type_="tel"), _box(0, "", "verificationPin"),
        # An id that only contains the letters of an excluded word ("cardiac", "invitee") is not refused.
        _box(0, "Enter the code", "cardiacPortalPin", type_="tel"), _box(0, "Code", "inviteeCodeBox"),
    ])
    def test_the_one_box_of_a_code_step_is_taken(self, box):
        assert [c.control for c in classify_sole_code_box([box], self.SENT)] == [box]

    @pytest.mark.parametrize("text", ["Redeem your code\nRedeem", "Enter the code shown on your TV\nActivate", "",
                                      "Verify your PIN\nEnter your PIN to sign in",
                                      "Redeem your code\nYour code was sent to your email",
                                      "Activate your device\nWe sent a code to your TV"])
    def test_a_page_that_says_no_code_was_sent_or_redeems_one_is_not_a_code_step(self, text):
        assert classify_sole_code_box([_box(0, "Enter the code", "Pin", type_="tel")], text) == []

    def test_any_other_box_a_visitor_can_type_into_means_no_match(self):
        code = _box(1, "Enter the code", "Pin", type_="tel")
        for other in (_box(0, "Email", "email", type_="email"), _box(0, "Search", "q", type_="search"),
                      _box(0, "Name", "name"), _box(0, "Password", "pw", type_="password"),
                      _box(0, "Date", "d", type_="date"), _box(0, "", "t", type_="time")):
            assert classify_sole_code_box([other, code], self.SENT) == []

    @pytest.mark.parametrize("box", [
        _box(0, "Enter promo code"), _box(0, "Gift card PIN"), _box(0, "ZIP code"), _box(0, "Name", "name"),
        _box(0, "Code", type_="password"), _box(0, "Code", type_="search"), _box(0, "Shipping", "shippingInfo"),
        _box(0, "", "giftcardPin"), _box(0, "", "promoCodeInput"), _box(0, "", "", max_length=1),
    ])
    def test_a_lone_box_that_is_not_a_code_is_not_taken(self, box):
        assert classify_sole_code_box([box], self.SENT) == []

    def test_a_select_beside_the_box_does_not_count_as_a_box(self):
        code = _box(1, "Enter the code", "Pin", type_="tel")
        assert [c.control.index for c in classify_sole_code_box([_box(0, "Country", "cc", type_="select"), code],
                                                                self.SENT)] == [1]


pytestmark_node = pytest.mark.skipif(NODE is None, reason="node is not installed")


def _probe(top: str, frames: list[tuple[str, bool]]) -> bool:
    from tools.browser_vault_tool import _code_frame_tab_probe

    setup = "window.location.origin = " + json.dumps(top) + ";\n" + "".join(
        "{ const f = add(document, 'iframe'); f.src = " + json.dumps(src) + "; f.getClientRects = () => ("
        + ("[1]" if shown else "[]") + "); }\n" for src, shown in frames)
    return _run(setup, _code_frame_tab_probe())


@pytestmark_node
class TestCodeFrameTabProbe:
    def test_a_google_page_rendering_the_payments_verification_frame_is_a_code_tab(self):
        assert _probe("https://ads.google.com",
                      [("https://payments.google.com/gp/w/u/2/identityverification?x=1", True)]) is True

    def test_a_hidden_frame_or_another_origin_is_not(self):
        assert _probe("https://ads.google.com", [("https://payments.google.com/gp/w/u/2/x", False)]) is False
        assert _probe("https://ads.google.com", [("https://evil.example/gp/w/u/2/x", True)]) is False

    def test_the_payments_frame_on_a_page_google_does_not_own_is_not(self):
        assert _probe("https://shop.example", [("https://payments.google.com/gp/w/u/2/x", True)]) is False
        assert _probe("https://evil-google.com", [("https://payments.google.com/gp/w/u/2/x", True)]) is False

    def test_the_tab_probe_includes_the_frame_rule(self):
        from tools.browser_vault_tool import _TAB_PROBES, _code_frame_tab_probe

        assert _code_frame_tab_probe() in _TAB_PROBES["otp"]


@pytestmark_node
def test_the_probe_and_python_agree_on_which_top_origins_vouch_for_the_frame():
    from tools.browser_vault_tool import CODE_FRAME_ORIGINS, code_frame_origins

    tops = ["https://ads.google.com", "https://google.com", "https://a.b.google.com", "https://evil-google.com",
            "https://ads.google.com.evil.example", "http://ads.google.com", "https://ads.google.com:8443",
            "https://shop.example"]
    rules = json.dumps([[p.pattern, list(o)] for p, o in CODE_FRAME_ORIGINS])
    js = _run("", "((rules, tops) => tops.map((t) => rules.some((r) => new RegExp('^(?:' + r[0] + ')$').test(t))))("
              + rules + ", " + json.dumps(tops) + ")")
    assert js == [bool(code_frame_origins(t)) for t in tops]


@pytestmark_node
def test_a_saved_login_tab_with_a_frame_on_its_other_saved_origin_is_a_code_tab():
    from agent.vault_store import VaultItemMeta
    from tools.browser_vault_tool import _code_frame_tab_probe

    login = VaultItemMeta(id="l", kind="login", label="x", origin="https://shop.example",
                          created_at="2026-01-01T00:00:00Z", allowed_origins=("https://shop.example", "https://auth.shop.example"))

    def probe(top, src):
        setup = ("window.location.origin = " + json.dumps(top) + ";\n{ const f = add(document, 'iframe'); f.src = "
                 + json.dumps(src) + "; f.getClientRects = () => [1]; }\n")
        return _run(setup, _code_frame_tab_probe(login))

    assert probe("https://shop.example", "https://auth.shop.example/2fa") is True
    assert probe("https://shopXexample", "https://auth.shop.example/2fa") is False  # the dot is literal
    assert probe("https://shop.example", "https://evil.example/2fa") is False
