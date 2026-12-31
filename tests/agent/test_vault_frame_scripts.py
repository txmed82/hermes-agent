"""The scripts a card-frame fill runs on the frame side and on the page side, executed in node against
the synthetic DOM of ``test_vault_fill_scripts``: the frame's own origin check that wraps every script
sent into a card frame, the page-side check that the page's focus rests on the frame before a
keystroke is sent into it, and the frame-side frame probe that gates typing there. No browser.
"""

from __future__ import annotations

import json

import pytest

from agent.vault_login_classifier import build_fill_js, build_inspection_js
from browser.supervisor_child_frames import _OWNER_FOCUSED_JS
from tests.agent.test_vault_fill_scripts import NODE, NONCE, _run
from tools.browser_vault_tool import _FOREIGN_FRAME_PROBE, _frame_guarded

pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")

STRIPE = "https://js.stripe.com"
SHOP = "https://example.com"  # the synthetic page's own origin


class TestFrameOriginGuard:
    _IN_STRIPE = "window.location.origin = " + json.dumps(STRIPE) + ";\n"

    def test_a_card_write_runs_on_the_frame_it_was_built_for(self):
        setup = self._IN_STRIPE + """
          const num = stamp(add(document, "input", { type: "text" }), 0);
          Object.defineProperty(num, "value", { get() { return this._v || ""; }, set(v) { this._v = v; } });
        """
        js = _frame_guarded(build_fill_js([{"index": 0, "token": "cc-number", "value": "4242424242424242"}],
                                          expected_origin=STRIPE, nonce=NONCE, frames=True), STRIPE)
        out = _run(setup + "\nglobalThis.__num = num;",
                   "(() => { const r = " + js + "; return { r, wrote: __num.value }; })()")
        assert out == {"r": {"filled": 1}, "wrote": "4242424242424242"}

    def test_a_frame_on_another_origin_never_evaluates_the_script(self):
        """The frame navigated (or was swapped) to another origin: the wrapped expression, which
        carries the card, is not even evaluated."""
        setup = 'window.location.origin = "https://evil.example"; globalThis.__ran = false;'
        js = _frame_guarded("(globalThis.__ran = true, { filled: 1 })", STRIPE)
        out = _run(setup, "(() => { const r = " + js + "; return { r, ran: __ran }; })()")
        assert out == {"r": {"refused": "origin_changed", "found": "https://evil.example"}, "ran": False}

    def test_the_inspection_answers_through_the_guard(self):
        setup = self._IN_STRIPE + 'add(document, "input", { type: "text", name: "cardnumber", getClientRects: () => [1] });'
        setup += "\nglobalThis.getComputedStyle = () => ({ display: 'block', visibility: 'visible' });"
        controls = _run(setup, _frame_guarded(build_inspection_js(NONCE, frames=True), STRIPE))
        assert isinstance(controls, list) and controls[0]["name"].startswith("cardnumber")


def _owner_check(setup: str, owner: str, origin: str = SHOP) -> dict:
    fn = _OWNER_FOCUSED_JS.replace("__ORIGIN__", json.dumps(origin))
    return _run("window.top = window; window.document = document;\n" + setup, "(" + fn + ").call(" + owner + ")")


class TestOwnerFocused:
    def test_focus_inside_the_card_frame_is_on_its_owner(self):
        setup = """
          const card = frame(document, "https://js.stripe.com", { readable: false });
          const num = add(card, "input"); num.focus();
          globalThis.__owner = card.frameElement;
        """
        assert _owner_check(setup, "__owner") == {"focused": True}

    def test_through_an_open_shadow_root_and_a_same_origin_frame(self):
        setup = """
          const host = shadowHost(document);
          const inner = frame(host.shadowRoot, "https://example.com");
          const card = frame(inner, "https://js.stripe.com", { readable: false });
          add(card, "input").focus();
          globalThis.__owner = card.frameElement;
        """
        assert _owner_check(setup, "__owner") == {"focused": True}

    def test_focus_on_the_page_is_not_on_the_frame(self):
        setup = """
          const card = frame(document, "https://js.stripe.com", { readable: false });
          add(document, "input").focus();
          globalThis.__owner = card.frameElement;
        """
        assert _owner_check(setup, "__owner") == {"focused": False}

    def test_focus_in_another_cross_origin_frame_is_not_on_this_one(self):
        """An ad frame next to the card frame took the focus: a keystroke now would land there."""
        setup = """
          const card = frame(document, "https://js.stripe.com", { readable: false });
          const ad = frame(document, "https://ads.example", { readable: false });
          add(ad, "input").focus();
          globalThis.__owner = card.frameElement;
        """
        assert _owner_check(setup, "__owner") == {"focused": False}

    def test_a_page_that_left_the_bound_origin_is_refused(self):
        setup = """
          const card = frame(document, "https://js.stripe.com", { readable: false });
          add(card, "input").focus();
          globalThis.__owner = card.frameElement;
          window.location.origin = "https://elsewhere.example";
        """
        assert _owner_check(setup, "__owner") == {"refused": "origin_changed", "found": "https://elsewhere.example"}

    def test_an_unreadable_top_is_refused(self):
        setup = """
          const card = frame(document, "https://js.stripe.com", { readable: false });
          add(card, "input").focus();
          globalThis.__owner = card.frameElement;
          window.top = { get location() { throw new Error("SecurityError"); } };
          window.document = document;
        """
        out = _run(setup, "(" + _OWNER_FOCUSED_JS.replace("__ORIGIN__", json.dumps(SHOP)) + ").call(__owner)")
        assert out == {"refused": "origin_changed", "found": None}


class TestFrameProbeInsideACardFrame:
    """Inside a card frame typing needs ``seen == 0`` and ``risky is False``; the probe must count a
    frame of the card frame's own even when it is hidden."""

    def test_a_card_frame_without_frames(self):
        setup = 'window.location.origin = "https://js.stripe.com"; add(document, "input");'
        assert _run(setup, _FOREIGN_FRAME_PROBE) == {"risky": False, "seen": 0, "shown": 0}

    def test_a_hidden_frame_inside_the_card_frame_is_counted(self):
        setup = """
          window.location.origin = "https://js.stripe.com";
          frame(document, "https://m.stripe.network", { readable: false, rendered: false });
        """
        assert _run(setup, _FOREIGN_FRAME_PROBE) == {"risky": False, "seen": 1, "shown": 0}
