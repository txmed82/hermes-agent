"""A payment fill also reaches the card fields in a cross-origin frame of the bound page: a processor's
hosted fields (Stripe Elements) or a frame on another of the item's own saved origins (Google Ads billing
embeds payments.google.com). Only frames the supervisor attributes to the bound page are used, every
frame script carries the frame's own origin check, every secret frame script first re-checks the page
embedding it, and a keystroke goes into a frame only under the same guards as on the page.

The supervisor is a fake shaped like ``CDPSupervisor``: page scripts and frame scripts are answered by
kind, and every call is logged in order. No real card number (4242... is Stripe's public test card).
"""

from __future__ import annotations

import json
from contextlib import ExitStack, nullcontext
from typing import Any, Optional
from unittest.mock import patch

import pytest

from agent.vault_store import VaultItemMeta
from tests.bot_desktop_lease import reset_lease
from bots.desktop import runtime

SHOP = "https://shop.example"
STRIPE = "https://js.stripe.com"
PAY = "https://payments.example"
CARD = {"card_number": "4242424242424242", "exp_month": "7", "exp_year": "2029", "cvc": "937",
        "billing_postal_code": "78701"}

_ZIP = {"autocomplete": "postal-code", "formIndex": 0, "index": 0, "label": "ZIP", "name": "zip", "type": "text"}
_CARD_FORM = [
    {"autocomplete": "cc-number", "formIndex": 0, "index": 0, "label": "Card number", "name": "cardnumber", "type": "text"},
    {"autocomplete": "cc-exp", "formIndex": 0, "index": 1, "label": "MM / YY", "name": "exp-date", "type": "text"},
    {"autocomplete": "cc-csc", "formIndex": 0, "index": 2, "label": "CVC", "name": "cvc", "type": "text"},
]


def _guard(origin: str) -> str:
    """The opening every script sent into a frame on ``origin`` must carry."""
    return "(() => { \"use strict\"; if (window.location.origin !== " + json.dumps(origin) + ") "


class _Sup:
    """One checkout tab on session S1 with the card frames ``frames`` (dicts as ``child_frames`` returns)."""

    def __init__(self, page_controls, frames, frame_controls=None):
        self.sid = "S1"
        self.page_controls = page_controls
        self.frames = frames
        self.frame_controls = frame_controls if frame_controls is not None else _CARD_FORM
        self.log: list[tuple[str, Any, str]] = []  # (where, frame id, expression)
        self.frame_typed: list[tuple[str, str]] = []
        self.page_typed: list[str] = []
        self.lookups: list[tuple] = []
        self.released: list[str] = []
        self.page_moved = False  # the embedding page's origin check answers "left"
        self.subframes = 0
        self.frame_probe = {"risky": False, "seen": 0}
        self.on_page_verify = lambda: None
        self.insert_answer: Optional[dict] = None

    def current_page_session(self):
        return self.sid

    def focus_page(self, origin, accept=None):
        return {"ok": True, "url": SHOP + "/checkout", "session_id": self.sid}

    # ── page ──
    def evaluate_runtime(self, expression, *, session_id=None, **kwargs):
        assert session_id == self.sid
        self.log.append(("page", None, expression))
        if "location.href" in expression:
            return {"ok": True, "result": SHOP + "/checkout", "document": 1}
        if "ok: true" in expression:
            if self.page_moved:
                return {"ok": True, "result": {"refused": "origin_changed", "found": "https://elsewhere.example"},
                        "document": 1}
            return {"ok": True, "result": {"ok": True}, "document": 1}
        if "risky, seen" in expression:  # a rendered card frame the page scripts cannot see into
            return {"ok": True, "result": {"risky": True, "seen": len(self.frames)}, "document": 1}
        if "reverted" in expression:
            self.on_page_verify()
            return {"ok": True, "result": {"landed": expression.count('"index"'), "reverted": 0, "missing": []},
                    "document": 1}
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
        return {"ok": True, "frames": list(self.frames)}

    def release_child_frames(self, session_id):
        self.released.append(session_id)

    def evaluate_frame(self, expression, *, session_id, frame_id):
        assert session_id == self.sid
        self.log.append(("frame", frame_id, expression))
        if 'refused: "focus_lost"' in expression:
            index = int(expression.split('"index": ', 1)[1].split(",", 1)[0])
            return {"ok": True, "result": {"focused": index}, "document": 3}
        if "risky, seen" in expression:
            return {"ok": True, "result": dict(self.frame_probe), "document": 3}
        if "ok: true" in expression:
            return {"ok": True, "result": {"ok": True}, "document": 3}
        if "reverted" in expression:
            return {"ok": True, "result": {"landed": expression.count('"index"'), "reverted": 0, "missing": []},
                    "document": 3}
        if "unstamped" in expression:
            return {"ok": True, "result": {"unstamped": True}, "document": 3}
        if "filled }" in expression:
            return {"ok": True, "result": {"filled": expression.count('"index"')}, "document": 3}
        if "cleared }" in expression:
            return {"ok": True, "result": {"cleared": 1}, "document": 3}
        return {"ok": True, "result": json.dumps(self.frame_controls), "document": 3}

    def frame_subframes(self, *, session_id, frame_id):
        return {"ok": True, "count": self.subframes}

    def insert_text_frame(self, text, *, session_id, frame_id, document, page_origin):
        assert session_id == self.sid and document == 3 and page_origin == SHOP
        if self.insert_answer is not None:
            return self.insert_answer
        self.frame_typed.append((frame_id, text))
        return {"ok": True}


class _Backend:
    name, display_name, needs_unlock = "local", "Test", False

    def __init__(self, meta):
        self.meta = meta
        self.resolved = 0

    def is_unlocked(self):
        return True

    def get_meta(self, handle):
        return self.meta

    def fill_context(self):
        return nullcontext()

    def resolve_secret(self, handle):
        self.resolved += 1
        return dict(CARD)

    def resolve_password(self, handle):
        return "pw-not-used"


def _meta(kind="payment", origins=(SHOP,)):
    return VaultItemMeta(id="vault_card", kind=kind, label="Test card", origin=origins[0],
                         created_at="2026-01-01T00:00:00Z", allowed_origins=tuple(origins),
                         **({"identifier_type": "email", "identifier": "a@b.example"} if kind == "login" else {}))


@pytest.fixture(autouse=True)
def _fresh_lease(monkeypatch):
    reset_lease()
    monkeypatch.setattr(runtime, "published_env", lambda: {"DISPLAY": ":37"})
    yield
    reset_lease()


def _fill(sup, meta, *, registered=None):
    from tools import browser_vault_tool

    backend = _Backend(meta)
    with ExitStack() as stack:
        stack.enter_context(patch("agent.vault_backends.backend_for_handle", return_value=backend))
        stack.enter_context(patch.object(browser_vault_tool, "_ensure_supervisor", return_value=sup))
        stack.enter_context(patch.object(browser_vault_tool, "_page_backend", return_value=None))
        stack.enter_context(patch.object(browser_vault_tool, "_bot_desktop_browser_session", return_value=False))
        stack.enter_context(patch.object(browser_vault_tool, "_confirm_payment_fill", return_value=True))
        stack.enter_context(patch.object(browser_vault_tool, "_FILL_VERIFY_STABLE_S", 0))
        stack.enter_context(patch.object(browser_vault_tool, "_TYPE_PER_KEY_DELAY_S", 0))
        if registered is not None:
            stack.enter_context(patch("agent.redact.register_vault_redaction_value",
                                      side_effect=lambda v: registered.append((len(sup.log), v))))
        out = json.loads(browser_vault_tool.browser_vault_fill("vault_card", task_id="t"))
    out["_resolved"] = backend.resolved
    return out


def _frame_scripts(sup, frame_id=None):
    return [e for where, fid, e in sup.log if where == "frame" and (frame_id is None or fid == frame_id)]


def _no_secret(out):
    text = json.dumps(out)
    return not any(v in text for v in (CARD["card_number"], CARD["cvc"]))


def test_a_stripe_card_frame_on_the_bound_page_gets_the_card():
    sup = _Sup([_ZIP], [{"frame_id": "O1", "origin": STRIPE, "oopif": True}])
    out = _fill(sup, _meta())
    assert out["success"] is True, out
    assert out["frames"] == [STRIPE]
    assert sorted(out["fields"]) == ["cc-csc", "cc-exp", "cc-number", "postal-code"]
    assert out["typed"] is True  # the card itself was typed in its frame (the page's ZIP went by script)
    assert [t for fid, t in sup.frame_typed if fid == "O1"][0] == CARD["card_number"]
    assert sup.page_typed == []
    assert _no_secret(out)
    assert out["_resolved"] == 1  # one resolve for the page and the frame
    # The lookup asks for the processor origin only (the page itself is walked in-page)...
    assert sup.lookups == [(SHOP, (STRIPE,))]
    # ...every script sent to the frame asserts the frame's own origin first...
    assert _frame_scripts(sup) and all(e.startswith(_guard(STRIPE)) for e in _frame_scripts(sup))
    # ...and on the way out the frame's stamps are removed and the frames let go.
    assert any("unstamped" in e for e in _frame_scripts(sup, "O1"))
    assert sup.released == ["S1"]


def test_every_secret_frame_script_follows_a_check_of_the_embedding_page():
    sup = _Sup([], [{"frame_id": "O1", "origin": STRIPE, "oopif": True}])
    assert _fill(sup, _meta())["success"] is True
    secret_at = [i for i, (where, _f, e) in enumerate(sup.log)
                 if where == "frame" and CARD["card_number"] in e]
    assert secret_at
    for i in secret_at:
        where, _fid, previous = sup.log[i - 1]
        assert where == "page" and "ok: true" in previous and json.dumps(SHOP) in previous


def test_a_page_that_left_the_bound_origin_gets_nothing_in_its_card_frame():
    sup = _Sup([_ZIP], [{"frame_id": "O1", "origin": STRIPE, "oopif": True}])

    def navigate_away():
        sup.page_moved = True  # after the merchant page's own part, before the frame is written

    sup.on_page_verify = navigate_away
    out = _fill(sup, _meta())
    assert out["success"] is False and out["error_type"] == "origin_changed"
    assert "elsewhere.example" in out["error"]
    assert not any(CARD["card_number"] in e or CARD["cvc"] in e for e in _frame_scripts(sup))
    assert sup.frame_typed == []
    assert _no_secret(out)
    assert sup.released == ["S1"]


def test_a_frame_on_another_saved_origin_of_the_item_gets_the_card():
    """Google Ads billing (ads) embeds the add-card form of payments: one item saved for both."""
    sup = _Sup([], [{"frame_id": "P1", "origin": PAY, "oopif": False}])
    out = _fill(sup, _meta(origins=(SHOP, PAY)))
    assert out["success"] is True and out["frames"] == [PAY]
    assert sup.lookups == [(SHOP, (STRIPE, PAY))]
    assert all(e.startswith(_guard(PAY)) for e in _frame_scripts(sup))
    assert [t for _f, t in sup.frame_typed][0] == CARD["card_number"]


def test_a_frame_on_any_other_origin_is_never_filled():
    """A frame the supervisor reports on an origin the fill did not ask for (not the processor's, not
    one the item is saved for) gets no script at all."""
    sup = _Sup([_ZIP], [{"frame_id": "E1", "origin": "https://evil.example", "oopif": True},
                        {"frame_id": "S2", "origin": SHOP, "oopif": False}])
    out = _fill(sup, _meta())
    assert out["success"] is True and "frames" not in out
    assert out["fields"] == ["postal-code"]
    assert _frame_scripts(sup) == []
    assert sup.lookups == [(SHOP, (STRIPE,))]


def test_a_login_never_looks_for_card_frames():
    sup = _Sup([{"autocomplete": "current-password", "formIndex": 0, "index": 0, "label": "", "name": "pw",
                 "type": "password"}], [{"frame_id": "O1", "origin": STRIPE, "oopif": True}])
    _fill(sup, _meta(kind="login"))
    assert sup.lookups == [] and _frame_scripts(sup) == [] and sup.released == []


def test_an_address_never_looks_for_card_frames():
    sup = _Sup([], [{"frame_id": "O1", "origin": STRIPE, "oopif": True}])
    _fill(sup, _meta(kind="address"))
    assert sup.lookups == [] and _frame_scripts(sup) == []


@pytest.mark.parametrize("gate", ["browser_lists_a_subframe", "script_sees_a_subframe", "script_sees_a_rendered_foreign_frame"])
def test_a_card_frame_that_holds_a_frame_gets_the_in_page_write_not_keystrokes(gate):
    sup = _Sup([], [{"frame_id": "O1", "origin": STRIPE, "oopif": True}])
    if gate == "browser_lists_a_subframe":
        sup.subframes = 1
    elif gate == "script_sees_a_subframe":
        sup.frame_probe = {"risky": False, "seen": 1}
    else:
        sup.frame_probe = {"risky": True, "seen": 0}
    out = _fill(sup, _meta())
    assert out["success"] is True and out["typed"] is False
    assert sup.frame_typed == []
    writes = [e for e in _frame_scripts(sup, "O1") if "filled }" in e]
    assert writes and "const insert = true;" in writes[0] and CARD["card_number"] in writes[0]


def test_focus_leaving_the_card_frame_stops_the_typing():
    sup = _Sup([], [{"frame_id": "O1", "origin": STRIPE, "oopif": True}])
    sup.insert_answer = {"ok": False, "error": "the page's focus is not on the frame", "code": "frame_not_focused"}
    out = _fill(sup, _meta())
    assert out["success"] is False and out["error_type"] == "focus_lost"
    assert sup.frame_typed == []
    assert _no_secret(out)


def test_a_frame_that_navigated_stops_the_typing():
    sup = _Sup([], [{"frame_id": "O1", "origin": STRIPE, "oopif": True}])
    sup.insert_answer = {"ok": False, "error": "the frame navigated since it was checked", "code": "document_changed"}
    out = _fill(sup, _meta())
    assert out["success"] is False and out["error_type"] == "page_navigated"
    assert out["filled_fields"] == 0 and "fields" not in out


def test_a_frame_refusal_after_the_page_part_says_what_the_page_holds():
    sup = _Sup([_ZIP], [{"frame_id": "O1", "origin": STRIPE, "oopif": True}])
    sup.insert_answer = {"ok": False, "error": "the frame navigated since it was checked", "code": "document_changed"}
    out = _fill(sup, _meta())
    assert out["success"] is False and out["error_type"] == "page_navigated"
    assert out["filled_fields"] == 1 and out["fields"] == ["postal-code"]
    assert _no_secret(out)


def test_a_tab_switch_before_a_frame_write_is_reported_as_a_move():
    """The embedding-page check is refused because the supervisor left the checked page session (another
    tool focused another tab): that is a move to retry, not the page leaving its origin."""
    sup = _Sup([_ZIP], [{"frame_id": "O1", "origin": STRIPE, "oopif": True}])
    real = sup.evaluate_runtime
    switched = []

    def moved_after_page(expression, *, session_id=None, **kwargs):
        if switched and "ok: true" in expression:
            return {"ok": False, "error": "the page session changed since it was validated", "code": "session_changed"}
        return real(expression, session_id=session_id, **kwargs)

    sup.on_page_verify = lambda: switched.append(True)
    sup.evaluate_runtime = moved_after_page
    out = _fill(sup, _meta())
    assert out["success"] is False and out["error_type"] == "supervisor_required"
    assert not any(CARD["card_number"] in e for e in _frame_scripts(sup))


def test_the_card_is_registered_for_redaction_before_any_frame_write():
    registered: list = []
    sup = _Sup([], [{"frame_id": "O1", "origin": STRIPE, "oopif": True}])
    assert _fill(sup, _meta(), registered=registered)["success"] is True
    first_secret = next(i for i, (_w, _f, e) in enumerate(sup.log) if CARD["card_number"] in e)
    numbers = [at for at, v in registered if v == CARD["card_number"]]
    assert numbers and numbers[0] <= first_secret


def test_a_frame_that_cannot_be_inspected_is_skipped():
    """A card frame whose inspection comes back refused (it navigated to another origin) is not filled,
    and the page's own fill stands."""
    sup = _Sup([_ZIP], [{"frame_id": "O1", "origin": STRIPE, "oopif": True}], frame_controls={"refused": "origin_changed"})
    out = _fill(sup, _meta())
    assert out["success"] is True and out["fields"] == ["postal-code"] and "frames" not in out
    assert not any(CARD["card_number"] in e for e in _frame_scripts(sup))


def test_no_card_field_anywhere_reports_the_page_error():
    sup = _Sup([], [{"frame_id": "O1", "origin": STRIPE, "oopif": True}], frame_controls=[])
    out = _fill(sup, _meta())
    assert out["success"] is False and "No payment form fields were found" in out["error"]
    assert out["_resolved"] == 0  # nothing to fill: the card was never resolved


def test_a_supervisor_lookup_failure_fills_the_page_only():
    sup = _Sup([_ZIP], [])
    sup.child_frames = lambda *a, **k: {"ok": False, "error": "x", "code": "session_changed"}
    out = _fill(sup, _meta())
    assert out["success"] is True and out["fields"] == ["postal-code"] and "frames" not in out
    assert _frame_scripts(sup) == []
