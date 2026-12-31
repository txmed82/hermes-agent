"""Login / checkout form control classifier for vault autofill.

Python port (~170 LOC) of Merit-Systems/OpenInstinct's
``lib/manager/server/kernel-login-autofill.ts`` (MIT). Classifies visible
input controls on a page into login-autofill tokens. The vault fill path
uses the classification to select the single best current-password control
and, when asked, the login's identifier control.

Scoring:
- exact autocomplete-token match ................ 100
- type=password (not new/confirm/create/repeat) .. 90
- type=email / type=tel .......................... 85
- label/name regex heuristics .................. 70-75
Hard exclusions: autocomplete ``new-password`` / ``one-time-code`` (checked
first), and label/name text matching ``(new|confirm|create|repeat)\\s*password``
(checked after a declared login token, which outranks the label).
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional
import itertools

LOGIN_AUTOFILL_TOKENS = ("username", "email", "tel", "current-password")

# Payment / address autocomplete tokens (WHATWG) the checkout fill targets. ``cc-exp`` (combined
# MM/YY) is derived at fill time from exp_month + exp_year. Field-name/label heuristics below back
# up sites that omit autocomplete attributes.
PAYMENT_AUTOFILL_TOKENS = ("cc-number", "cc-name", "cc-exp", "cc-exp-month", "cc-exp-year", "cc-csc")
ADDRESS_AUTOFILL_TOKENS = ("address-line1", "address-line2", "address-level2", "address-level1",
                           "postal-code", "country-name", "country")
_CHECKOUT_HEURISTICS = (
    (re.compile(r"\b(?:card\s*number|cardnumber|ccnumber|cc\s*num|pan)\b"), "cc-number"),
    (re.compile(r"\b(?:name\s*on\s*card|cardholder|cc\s*name|ccname)\b"), "cc-name"),
    (re.compile(r"\b(?:cvc|cvv|csc|security\s*code|card\s*code)\b"), "cc-csc"),
    (re.compile(r"\b(?:exp(?:iry|iration)?\s*month|exp\s*mm|ccmonth)\b"), "cc-exp-month"),
    (re.compile(r"\b(?:exp(?:iry|iration)?\s*year|exp\s*yy(?:yy)?|ccyear)\b"), "cc-exp-year"),
    (re.compile(r"\b(?:exp(?:iry|iration)?(?:\s*date)?|mm\s*yy|valid\s*thru)\b"), "cc-exp"),
    (re.compile(r"\b(?:address\s*(?:line\s*)?2|apt|suite|unit)\b"), "address-line2"),
    (re.compile(r"\b(?:address(?:\s*line\s*1)?|street)\b"), "address-line1"),
    (re.compile(r"\b(?:city|town|locality)\b"), "address-level2"),
    (re.compile(r"\b(?:state|province|region|county)\b"), "address-level1"),
    (re.compile(r"\b(?:zip|postal|postcode)\b"), "postal-code"),
    (re.compile(r"\b(?:country)\b"), "country-name"),
)

_EXCLUDED_AUTOCOMPLETE = {"new-password", "one-time-code"}

_RE_EXCLUDED_PASSWORD = re.compile(r"\b(?:new|confirm|create|repeat)\s*password\b")
_RE_EMAIL = re.compile(r"\b(?:e[\s-]?mail|email address)\b")
_RE_TEL = re.compile(r"\b(?:phone|telephone|mobile)\b")
_RE_USERNAME = re.compile(
    r"\b(?:user\s*name|username|login|account|member|membership|mileageplus)\b"
)


def _normalize_text(value: str) -> str:
    value = unicodedata.normalize("NFKD", value).lower()
    return re.sub(r"[^a-z0-9]+", " ", value).strip()


@dataclass(frozen=True)
class LoginControl:
    """Descriptor of a visible input control, as inspected in the page."""

    autocomplete: str
    form_index: Optional[int]
    index: int
    label: str
    name: str
    type: str
    max_length: Optional[int] = None

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> LoginControl:
        form_index = raw.get("formIndex", raw.get("form_index"))
        max_length = raw.get("maxLength", raw.get("max_length"))
        return cls(
            autocomplete=str(raw.get("autocomplete") or ""),
            form_index=int(form_index) if form_index is not None else None,
            index=int(raw.get("index") or 0),
            label=str(raw.get("label") or ""),
            name=str(raw.get("name") or ""),
            type=str(raw.get("type") or ""),
            max_length=int(max_length) if max_length is not None else None,
        )


@dataclass(frozen=True)
class ClassifiedLoginControl:
    control: LoginControl
    score: int
    token: str


def is_excluded_login_control(control: LoginControl) -> bool:
    """The hard exclusions: a control that is never a login fill target, whatever else it says
    (autocomplete ``new-password`` / ``one-time-code``, a new/confirm/create/repeat password label).
    Any fallback that picks a login control without classifying it must honour these too."""
    if any(t in _EXCLUDED_AUTOCOMPLETE for t in control.autocomplete.lower().split()):
        return True
    return bool(_RE_EXCLUDED_PASSWORD.search(_searchable(control)))


def _searchable(control: LoginControl) -> str:
    return _normalize_text(" ".join(part for part in (control.name, control.label) if part))


def classify_login_control(control: LoginControl) -> Optional[ClassifiedLoginControl]:
    """Classify one control, or return None if it is not a login fill target."""
    autocomplete_tokens = control.autocomplete.lower().split()
    if any(t in _EXCLUDED_AUTOCOMPLETE for t in autocomplete_tokens):
        return None
    # A login token the page declares outranks the label text, as before the shared helper existed.
    for token in LOGIN_AUTOFILL_TOKENS:
        if token in autocomplete_tokens:
            return ClassifiedLoginControl(control, 100, token)
    if is_excluded_login_control(control):
        return None

    searchable = _searchable(control)
    if control.type == "password":
        return ClassifiedLoginControl(control, 90, "current-password")
    if control.type == "email":
        return ClassifiedLoginControl(control, 85, "email")
    if control.type == "tel":
        return ClassifiedLoginControl(control, 85, "tel")
    if _RE_EMAIL.search(searchable):
        return ClassifiedLoginControl(control, 75, "email")
    if _RE_TEL.search(searchable):
        return ClassifiedLoginControl(control, 75, "tel")
    if _RE_USERNAME.search(searchable):
        return ClassifiedLoginControl(control, 70, "username")
    return None


_RE_OTP = re.compile(
    r"\b(?:one[\s-]?time|verification|security|auth(?:entication|enticator)?|2fa|two[\s-]?factor|mfa|totp|otp|"
    r"passcode|sms)\b.*\b(?:code|pin|token)\b|\b(?:otp|totp|2fa|mfa|verification\s*code|passcode)\b"
)


def classify_otp_controls(controls: list[LoginControl]) -> list[ClassifiedLoginControl]:
    """The controls that take a second-factor code. ``autocomplete=one-time-code`` is authoritative;
    otherwise a text/tel/number input whose name/label says code/OTP/2FA/verification. Some sites split
    the code into one input per digit (``maxlength=1`` boxes): they are returned in DOM order and the
    fill spreads the code across them."""
    out: list[ClassifiedLoginControl] = []
    for c in controls:
        tokens = c.autocomplete.lower().split()
        if "one-time-code" in tokens:
            out.append(ClassifiedLoginControl(c, 100, "one-time-code"))
            continue
        if c.type not in ("text", "tel", "number", "password", ""):
            continue
        if _RE_OTP.search(_normalize_text(" ".join(p for p in (c.name, c.label) if p))):
            out.append(ClassifiedLoginControl(c, 70, "one-time-code"))
    return out


# A box labelled only "Code" (Google Payments' "Confirm your payment method" form) or "PIN" is a code box
# for ``enter_code``, unless the label names a code that is not a one-time code.
_RE_BARE_CODE = re.compile(r"\b(?:code|pin)\b")
_RE_NOT_A_ONE_TIME_CODE = re.compile(
    r"\b(?:promo(?:tion(?:al)?)?|coupon|discount|voucher|gift|referral|invite|invitation|zip|postal|post|postcode|"
    r"country|area|dial(?:ling)?|region|currency|language|tax|vat|product|item|sku|bar|qr|source|cvc|cvv|csc|"
    r"card|sort|swift|bic|branch|routing|iban|bank|search|error|reference|order|tracking|booking|serial|"
    r"licen[cs]e|employee|member|account|customer|client|style|colou?r|hs|naics|sic)\b"
)
# A card's own security code: never a box for a one-time code unless the page declares it one.
_RE_CARD_CODE = re.compile(r"\b(?:cvc|cvv|cvv2|csc|cvn|cid|card\s+(?:security\s+|verification\s+value\s+)?code)\b")
_RE_SECURITY_CODE = re.compile(r"\b(?:security\s+code|card\s+verification)\b")
_RE_CARD_NUMBER = re.compile(r"\b(?:card\s*number|cardnumber|cc\s*number)\b")
# The per-digit widget with no labels at all: this many adjacent ``maxlength=1`` boxes in one form, each
# whose label (names and ids are markup, not words) says nothing or only which box it is ("Digit 3",
# "Character 2 of 6").
_SPLIT_CODE_BOXES = range(4, 9)
_DIGIT_BOX_WORDS = re.compile(r"(?:(?:digit|number|character|char|box|input|field|position)\s*)?(?:\d+(?:\s*of\s*\d+)?)?\s*")


def _words(c: LoginControl) -> str:
    return _normalize_text(" ".join(p for p in (c.name, c.label) if p))


def classify_code_controls(controls: list[LoginControl], *, loose: bool = True) -> list[ClassifiedLoginControl]:
    """The controls ``enter_code`` may type a one-time code into.

    First every control ``classify_otp_controls`` takes, except a card's security code: a CVC box, and on a
    part that holds card fields a box that says "security code" or "card verification" (unless the page declares either
    ``one-time-code``). Only when there is none and ``loose`` (the caller has looked everywhere for a strict
    one first): a text/tel/number box whose name or label says just ``code`` or ``PIN`` (score 50; never a
    promo, postal, bank, account, card or similar code), else an unlabelled per-digit widget: 4 to 8 adjacent
    ``maxlength=1`` text/tel/number boxes in one form, nothing else one-character there and each saying at most
    which box it is ("Digit 3"; score 40).
    ``classify_otp_controls`` itself is unchanged: a login's identifier selection uses it to exclude code
    boxes, and a looser rule there would drop real usernames."""
    checkout = any(any(t.startswith("cc-") for t in c.autocomplete.lower().split()) or _RE_CARD_NUMBER.search(_words(c))
                   for c in controls)

    def card_box(c: LoginControl) -> bool:
        words = _words(c)
        return (bool(_RE_CARD_CODE.search(words)) or any(t.startswith("cc-") for t in c.autocomplete.lower().split())
                or (checkout and bool(_RE_SECURITY_CODE.search(words))))

    strict = [c for c in classify_otp_controls(controls) if c.score == 100 or not card_box(c.control)]
    if strict or not loose:
        return strict
    boxes = [c for c in controls if c.type in ("text", "tel", "number", "")]
    named = [ClassifiedLoginControl(c, 50, "one-time-code") for c in boxes
             if _RE_BARE_CODE.search(_words(c)) and not _RE_NOT_A_ONE_TIME_CODE.search(_words(c)) and not card_box(c)
             and "postal-code" not in c.autocomplete.lower().split()]
    if named:
        return named
    singles = sorted((c for c in boxes if c.max_length == 1), key=lambda c: c.index)
    if len(singles) in _SPLIT_CODE_BOXES and len({c.form_index for c in singles}) == 1 \
            and all(_DIGIT_BOX_WORDS.fullmatch(_normalize_text(c.label)) for c in singles) \
            and all(b.index - a.index == 1 for a, b in itertools.pairwise(singles)):
        return [ClassifiedLoginControl(c, 40, "one-time-code") for c in singles]
    return []


# What a page that is only a code step says around its box (``classify_sole_code_box``): that a code was sent
# (by text, by email), or that it is a second step (2-Step, an authenticator app, a one-time code). Read on the
# page's normalized visible text. A "Redeem your code" or "Enter the code shown on your TV" page says none of it,
# and neither does a login PIN page ("Verify your PIN"): "verify" alone is not enough.
_RE_CODE_STEP_TEXT = re.compile(r"\b(?:sent|texted|emailed|2 step|two step|authenticator|one time)\b")
# A page that redeems or activates something with a code is never a code step, even when it says the code was
# sent ("Your gift code was sent to your email").
_RE_NOT_A_CODE_STEP_TEXT = re.compile(r"\b(?:redeem|redemption|gift|giftcard|promo|promotional|coupon|voucher|"
                                      r"activate|activation|discount|referral)\b")
# Words naming a code that is not a one-time code, read word by word on the camelCase-split name and label, so
# "giftcardPin" and "promoCodeInput" are refused while an id that merely contains such letters is not.
_RE_RUN_TOGETHER_NOT_A_CODE = re.compile(r"\b(?:giftcard|gift|promo|coupon|voucher|redeem|referral|discount|card|"
                                         r"invite|invitation|activate|activation)\b")


def _camel_words(value: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", value)


def classify_sole_code_box(controls: list[LoginControl], page_text: str) -> list[ClassifiedLoginControl]:
    """The top page's code box when the page is a verification step and nothing else: the ONLY box a visitor
    can type into (every inspected control but a <select> counts, so a date or a second text box disqualifies
    the page), a text/tel/number box that ``classify_code_controls`` takes (strict, or the loose "Code"/"PIN"
    rule that never takes a promo, postal, account or card code), on a page whose visible text
    (``page_text``) says a code was sent or that this is a second step, and says nothing of redeeming or
    activating anything. Google's "Verify it's you" window
    ("Enter the 6-digit code Google just sent", one box labelled "Enter the code") is such a page; the strict
    rule alone does not take its box. A per-digit widget never counts here. The box's name, id and label are
    read with their camelCase words apart, as Google names it (``idvPin``)."""
    text = _normalize_text(page_text or "")
    if not _RE_CODE_STEP_TEXT.search(text) or _RE_NOT_A_CODE_STEP_TEXT.search(text):
        return []
    typed = [c for c in controls if c.type != "select"]
    if len(typed) != 1 or typed[0].type not in ("text", "tel", "number", ""):
        return []
    box = typed[0]
    split = replace(box, name=_camel_words(box.name), label=_camel_words(box.label))
    if _RE_RUN_TOGETHER_NOT_A_CODE.search(_normalize_text(f"{split.name} {split.label}")):
        return []
    return [ClassifiedLoginControl(box, c.score, c.token) for c in classify_code_controls([split])]


def select_password_fill(
    classified: list[ClassifiedLoginControl],
    password: str,
) -> list[dict[str, Any]]:
    """Select the single best current-password control to fill.

    This picks the highest-scoring ``current-password`` control (ties broken
    by DOM order) and returns ``[{"index": int, "token": "current-password",
    "value": password}]`` or ``[]`` when no password field exists. The
    identifier is a separate fill: see the tool's identifier selection.
    """
    passwords = [c for c in classified if c.token == "current-password"]
    if not passwords or not password:
        return []
    best_password = min(passwords, key=lambda c: (-c.score, c.control.index))
    return [
        {
            "index": best_password.control.index,
            "token": "current-password",
            "value": password,
        }
    ]


def classify_checkout_control(control: LoginControl) -> Optional[ClassifiedLoginControl]:
    """Classify one control as a payment/address fill target (autocomplete token exact match 100,
    label/name heuristic 70), or None. Password/email inputs are never checkout targets."""
    tokens = [t for t in control.autocomplete.lower().split() if t]
    for token in PAYMENT_AUTOFILL_TOKENS + ADDRESS_AUTOFILL_TOKENS:
        if token in tokens:
            return ClassifiedLoginControl(control, 100, "country-name" if token == "country" else token)
    if control.type in ("password", "email"):
        return None
    searchable = _normalize_text(" ".join(part for part in (control.name, control.label) if part))
    for pattern, token in _CHECKOUT_HEURISTICS:
        if pattern.search(searchable):
            return ClassifiedLoginControl(control, 70, token)
    return None


def _expiry_words(control: LoginControl) -> set[str]:
    """The words of a control's name and label: ``MM/YY`` reads as ``{"mm", "yy"}``, ``MMYY`` as ``{"mmyy"}``."""
    return set(_normalize_text(" ".join(part for part in (control.name, control.label) if part)).split())


def _format_expiry(token: str, control: LoginControl, month: str, year: str) -> str:
    """The expiry value in the form ``control`` takes, from the saved month and year.

    A field that holds two characters (``maxlength`` 2 or 3) or says ``YY`` gets a two-digit year: a
    four-digit year typed into it is cut to ``20`` or, written by script past the limit, rejected as
    "too far into the future". A field that says ``YYYY`` gets four digits. A month box that holds two
    characters, says ``MM`` or is a ``<select>`` gets the zero-padded month (``07``, which also names
    an option ``7``). A combined field gets ``MM/YY``, ``MM/YYYY`` when it says ``YYYY`` (and has room),
    ``MMYYYY`` when it says so, or ``MMYY`` when it holds four characters or says ``MMYY``. A year field
    that says nothing gets the year as saved, as before, or four digits when it holds exactly four.
    """
    words = _expiry_words(control)
    limit = control.max_length
    m2 = month.zfill(2) if month.isdigit() and len(month) <= 2 else month
    if not year.isdigit() or len(year) not in (2, 4):
        y4 = y2 = year
    else:
        y4 = year if len(year) == 4 else "20" + year
        y2 = y4[-2:]
    if token == "cc-exp-month":
        return m2 if limit == 2 or "mm" in words or control.type == "select" else month
    if token == "cc-exp-year":
        if limit is not None and limit < 4:
            return y2
        if "yyyy" in words or "mmyyyy" in words:
            return y4
        if "yy" in words or "mmyy" in words:
            return y2
        return y4 if limit == 4 else year
    # cc-exp
    if "mmyyyy" in words:
        return m2 + y4 if limit is None or limit >= 6 else m2 + y2  # no separator either way
    if limit == 4 or "mmyy" in words:
        return m2 + y2
    if ("yyyy" in words or "mmyyyy" in words) and (limit is None or limit >= 7):
        return f"{m2}/{y4}"
    return f"{m2}/{y2}"


def select_checkout_fills(classified: list[ClassifiedLoginControl], secret: dict[str, str],
                          field_tokens: dict[str, str]) -> list[dict[str, Any]]:
    """Map a payment/address secret payload onto the best control per autocomplete token.

    ``field_tokens`` is ``PAYMENT_FIELDS`` / ``ADDRESS_FIELDS`` (agent/vault_store.py). A combined
    ``cc-exp`` control gets the month and year in the form it takes (``MM/YY`` by default, see
    ``_format_expiry``) and then suppresses the separate month/year fills; separate month and year
    controls get them in their own form too (a ``YY`` box gets two digits). Returns
    ``[{"index", "token", "value"}]``: one control per token, highest score then DOM order.
    """
    values: dict[str, str] = {tok: secret[f] for f, tok in field_tokens.items() if secret.get(f)}
    expiry = ("cc-exp-month" in values and "cc-exp-year" in values) and (
        str(values["cc-exp-month"]).strip(), str(values["cc-exp-year"]).strip())
    if expiry:
        values["cc-exp"] = ""  # formatted for the control that takes it
    fills: list[dict[str, Any]] = []
    for token, value in values.items():
        candidates = sorted((c for c in classified if c.token == token), key=lambda c: (-c.score, c.control.index))
        if candidates:
            best = candidates[0].control
            if expiry and token in ("cc-exp", "cc-exp-month", "cc-exp-year"):
                value = _format_expiry(token, best, *expiry)
            fills.append({"index": best.index, "token": token, "value": value})
    if any(f["token"] == "cc-exp" for f in fills):
        fills = [f for f in fills if f["token"] not in ("cc-exp-month", "cc-exp-year")]
    return fills


# JS expression evaluated in the page to inspect candidate input controls.
# Ported from OpenInstinct's nativeLoginControlInspectionExpression.
# Inspection stamps every input with its index under an attribute named for the inspection's nonce
# (``data-hermes-vault-slot-<nonce>``); the fill script resolves targets by the stamp of ITS OWN
# inspection instead of re-querying by position, so neither a DOM reflow nor a second inspection in
# between can redirect the password into another field. One attribute per operation: two operations
# overlapping on one tab (a user fill beside an agent fill) neither overwrite nor remove each
# other's stamps.
INSPECTION_STAMP_ATTR = "data-hermes-vault-slot"


def build_otp_fills(otp_controls: list[ClassifiedLoginControl], code: str) -> list[dict[str, Any]]:
    """One fill per box. Default: the single best-scoring code field takes the whole code.

    Per-digit entry only when the page unmistakably uses it: exactly len(code) OTP controls that are all
    ``maxlength=1``, all in the same form, and adjacent in DOM order (the classic N-box widget). Anything
    looser (several code-like inputs scattered over a page) gets ONE field, never a digit sprayed across
    unrelated inputs."""
    best = max(otp_controls, key=lambda c: c.score)
    boxes = sorted((c for c in otp_controls if c.control.max_length == 1), key=lambda c: c.control.index)
    if (len(boxes) == len(code)
            and len({b.control.form_index for b in boxes}) == 1
            and all(b.control.index - a.control.index == 1 for a, b in itertools.pairwise(boxes))):
        return [{"index": b.control.index, "token": "one-time-code", "value": ch} for b, ch in zip(boxes, code)]
    return [{"index": best.control.index, "token": "one-time-code", "value": code}]


# Same-origin child frames. Google Payments (and other embedded checkouts) render the card form in an
# iframe of the bound origin inside the bound page: a script that stops at the top document finds no
# card field. A checkout fill (``frames=True``) therefore also walks into a child frame whose own
# origin is exactly the page's (``location`` is unforgeable, so a frame cannot claim another origin),
# and only into such a frame: a cross-origin frame's document is out of reach, and a frame on the same
# site under another origin (a subdomain) is not walked either. Each script that carries a value or
# decides where one is typed asserts the TOP page's origin first (``_ORIGIN_GUARD_JS``), so every frame
# it walks is on the bound origin and inside the bound page (inspection and stamp removal carry no
# value). A login never walks frames.
_SAME_ORIGIN_DOCUMENT_JS = """  const sameOriginDocument = (e) => {
    if (e.tagName !== "IFRAME" && e.tagName !== "FRAME") return null;
    try {
      const w = e.contentWindow;
      return w && w.location.origin === window.location.origin ? e.contentDocument : null;
    } catch (_) { return null; }  // another origin: reading its location throws
  };"""

# The document and every open shadow root (and, with frames, every same-origin child frame's document
# and its shadow roots) the controls of one operation can live in.
_ROOTS_JS = """__SAME_ORIGIN_DOCUMENT__
  const frames = __FRAMES__;
  const roots = [];
  (function walk(root) {
    roots.push(root);
    for (const e of root.querySelectorAll("*")) {
      if (e.shadowRoot) walk(e.shadowRoot);
      const inner = frames ? sameOriginDocument(e) : null;
      if (inner) walk(inner);
    }
  })(document);"""


def _roots_js(frames: bool) -> str:
    return (_ROOTS_JS.replace("__SAME_ORIGIN_DOCUMENT__", _SAME_ORIGIN_DOCUMENT_JS)
            .replace("__FRAMES__", "true" if frames else "false"))


def build_inspection_js(nonce: str, *, frames: bool = False) -> str:
    """``frames=True`` (a checkout fill) also inspects the controls of same-origin child frames; see
    ``_SAME_ORIGIN_DOCUMENT_JS``. Controls are numbered across the page and those frames in one walk."""
    return (_LOGIN_CONTROL_INSPECTION_JS_TEMPLATE.replace("__NONCE__", json.dumps(nonce))
            .replace("__SAME_ORIGIN_DOCUMENT__", _SAME_ORIGIN_DOCUMENT_JS)
            .replace("__FRAMES__", "true" if frames else "false"))


_LOGIN_CONTROL_INSPECTION_JS_TEMPLATE = """(() => {
  const nonce = __NONCE__;
  // Shadow-piercing collect: many logins (Home Assistant, custom-element SPAs) render their
  // form inside a shadow root, where document.querySelectorAll never sees it. Walk every
  // element (shadow hosts can be anything, not just inputs) and recurse into open shadow roots.
  // Forms are collected in the same walk: document.forms misses a <form> inside a shadow root, which
  // would leave its controls ungrouped (formIndex null) and merge split OTP boxes across forms.
  const elements = [];
  const forms = [];
__SAME_ORIGIN_DOCUMENT__
  const frames = __FRAMES__;
  (function walk(root) {
    for (const e of root.querySelectorAll("*")) {
      if (e.tagName === "INPUT" || e.tagName === "SELECT") elements.push(e);
      else if (e.tagName === "FORM") forms.push(e);
      if (e.shadowRoot) walk(e.shadowRoot);
      const inner = frames ? sameOriginDocument(e) : null;
      if (inner) walk(inner);
    }
  })(document);
  elements.forEach((element, index) => element.setAttribute("data-hermes-vault-slot-" + nonce, String(index)));
  const out = elements.flatMap((element, index) => {
    if (element.disabled || element.readOnly) return [];
    if (["hidden", "submit", "button", "reset", "file", "image", "checkbox", "radio"].includes(element.type)) return [];
    const style = getComputedStyle(element);
    if (style.display === "none" || style.visibility === "hidden" || element.getClientRects().length === 0) return [];
    const labels = element.labels ? Array.from(element.labels, (l) => l.textContent || "") : [];
    const ariaText = (element.getAttribute("aria-labelledby") || "")
      .split(/\\s+/).filter(Boolean)
      .map((id) => { const r = element.getRootNode(); const n = (r.getElementById ? r.getElementById(id) : null) || document.getElementById(id); return n ? (n.textContent || "") : ""; })
      .join(" ");
    const resolvedFormIndex = element.form ? forms.indexOf(element.form) : -1;
    return [{
      // The attribute, not the property: Chromium reports "" for a token list it rejects
      // ("off one-time-code"), which would hide the token the exclusions look for.
      autocomplete: element.getAttribute("autocomplete") || "",
      formIndex: resolvedFormIndex >= 0 ? resolvedFormIndex : null,
      index,
      maxLength: element.maxLength > 0 ? element.maxLength : null,
      label: [
        ...labels,
        element.getAttribute("aria-label") || "",
        ariaText,
        element.getAttribute("placeholder") || "",
        element.getAttribute("title") || "",
      ].join(" "),
      name: [element.name, element.id].join(" "),
      type: element.tagName === "SELECT" ? "select" : (element.type || ""),
    }];
  });
  return JSON.stringify(out);
})()"""


def build_fill_js(fills: list[dict[str, Any]], expected_origin: str, nonce: str = "", *,
                  frames: bool = False, insert: bool = False) -> str:
    """Build a JS expression that fills the selected controls and reports only a count. The
    returned expression never echoes the values back.

    ``expected_origin`` is asserted against ``window.location.origin`` synchronously inside the SAME
    evaluated script, immediately before any write. If the page navigated between inspection and fill
    (TOCTOU), the script writes nothing and returns ``{"refused": "origin_changed", "found": <actual>}``:
    proof scope equals mutation scope (#88706). Targets resolve by the stamp of THIS inspection
    (``data-hermes-vault-slot-<nonce>="<index>"``); a ``current-password`` fill additionally
    requires ``type=password``; ``<select>`` controls (country, state, expiry month) match an option by value or visible text. The stamps stay
    for the read-back; every caller removes them afterwards (``build_unstamp_js``) so later
    model-driven DOM reads cannot address the filled controls deterministically.
    ``frames=True`` (a checkout fill) also reaches controls in same-origin child frames.
    ``insert=True`` (a card the fill could not type) writes each text field with the browser's own
    ``insertText`` editing command on the focused field: the page sees a trusted ``input`` event, as
    from a paste, where a value set by script and a synthetic event are ignored by some forms (Google
    Payments). It runs inside this script, right after the field takes focus in its own document, so
    nothing can move the focus in between; a field it did not reach gets the value setter as before.
    """
    payload = json.dumps(
        [{"index": f["index"], "token": f.get("token", "current-password"), "value": f["value"]} for f in fills]
    )
    return (_guarded(_FILL_JS_TEMPLATE, expected_origin).replace("__ROOTS__", _roots_js(frames))
            .replace("__INSERT__", "true" if insert else "false")
            .replace("__OPTION_MATCH__", _OPTION_MATCH_JS)
            .replace("__FILLS__", payload).replace("__NONCE__", json.dumps(nonce)))


# The opening of every script that carries a vault value or decides where one is typed. Strict mode
# first: a sloppy-mode function is reachable from any page function it calls through ``caller``, and
# its source text, literal values included, with it. Then the origin, before any value is referenced:
# a page that navigated (a login that submits on input, a retargeted tab) gets a refusal and nothing
# else. ``window.location`` is unforgeable, so the page cannot answer this check for another origin.
# Every script after this point returns its verdict as a null-prototype object literal, never through
# a page-owned function: a page that replaced ``JSON.stringify`` or ``String`` would otherwise write
# the answer (``{"focused": 1}`` from the redirected tab) the tool decides on. A literal's own data
# properties are set without touching the page's prototypes, and CDP ``returnByValue`` serialises
# them natively. ``__proto__: null`` is literal syntax, so no page code runs to build it, and it keeps
# the verdict off ``Object.prototype``: a transport that awaits the result (CDP ``awaitPromise``, an
# awaiting plugin backend) resolves an object with a ``then`` as a thenable, and a page-defined
# ``Object.prototype.then`` would hand back its own verdict instead. Only the top-level value is
# resolved that way, so the read-back's nested ``missing`` array is safe as an array.
_ORIGIN_GUARD_JS = """  "use strict";
  if (window.location.origin !== __EXPECTED_ORIGIN__) {
    return { __proto__: null, refused: "origin_changed", found: window.location.origin };
  }"""


def _guarded(template: str, expected_origin: str) -> str:
    return template.replace("__ORIGIN_GUARD__", _ORIGIN_GUARD_JS.replace(
        "__EXPECTED_ORIGIN__", json.dumps(expected_origin)))


# How a requested value names a <select> option: by value or visible text, trimmed and
# case-insensitive, and an expiry month "07" also names option "7". The fill script picks the first
# option this matches; the read-back accepts the selected option only if it matches too, so the two
# can never disagree about what "the right option" is.
_OPTION_MATCH_JS = """  const norm = (t) => String(t || "").trim().toLowerCase();
  const optionMatches = (o, value, token) => {
    const want = norm(value);
    // An expiry year list may name 2029 as "29", or 29 as "2029".
    const year = token === "cc-exp-year" && /^\\d{2}(\\d{2})?$/.test(want)
      ? (want.length === 4 ? want.slice(2) : "20" + want) : null;
    return [o.value, o.textContent].some((t) => norm(t) === want || norm(t) === want.replace(/^0/, "")
      || (year !== null && norm(t) === year));
  };"""


_FILL_JS_TEMPLATE = """(() => {
__ORIGIN_GUARD__
  const fills = __FILLS__;
  const nonce = __NONCE__;
  const insert = __INSERT__;
  const slot = "data-hermes-vault-slot-" + nonce;
  // Stamped controls may live inside a shadow root (see the inspection script's walk): collect the
  // document and every open shadow root once, then look each stamp up in those roots.
__ROOTS__
  const find = (selector) => roots.flatMap((r) => Array.from(r.querySelectorAll(selector)));
  let filled = 0;
__OPTION_MATCH__
  for (const f of fills) {
    const el = find("[" + slot + '="' + f.index + '"]')[0];
    if (!el || (f.token === "current-password" && el.type !== "password")) continue;
    try {
      if (el.tagName === "SELECT") {
        const opt = Array.from(el.options).find((o) => optionMatches(o, f.value, f.token));
        if (opt) { el.value = opt.value; el.dispatchEvent(new Event("change", { bubbles: true, composed: true })); filled += 1; }
        continue;
      }
      el.focus();
      // The browser's own editing command, on the field that holds focus in its document (a shadow
      // root's or a frame's): a trusted input event. Checked and run in this one synchronous script.
      const doc = el.ownerDocument;
      const holder = el.getRootNode ? el.getRootNode() : doc;
      let inserted = false;
      if (insert && el.tagName === "INPUT" && doc && typeof doc.execCommand === "function" && holder.activeElement === el) {
        try {
          // Emptied first (no event: the command's input event then carries the whole value), so an
          // old value the selection did not cover cannot stay beside the new one.
          const empty = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value");
          if (empty && empty.set) empty.set.call(el, ""); else el.value = "";
          el.select();  // a select handler can move the focus: check again right before the command
          inserted = holder.activeElement === el && doc.execCommand("insertText", false, f.value) && el.value.length > 0;
        } catch (e) { inserted = false; }
      }
      if (!inserted) {
        const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value");
        // one-time-code split into single-character boxes: f.value is the slice for THIS box (see build_otp_fills)
        if (setter && setter.set) { setter.set.call(el, f.value); } else { el.value = f.value; }
        // composed: a component listening on its shadow host must see the value change too.
        // data: is what a framework-controlled input reads. React/Vue ignore an InputEvent without it
        // and leave their own state empty, which reads as a filled DOM field the page still rejects.
        el.dispatchEvent(new InputEvent("input", { bubbles: true, composed: true, data: f.value, inputType: "insertText" }));
      }
      el.dispatchEvent(new Event("change", { bubbles: true, composed: true }));
      if (el.value.length > 0) filled += 1;
    } catch (e) { /* skip */ }
  }
  // Stamps stay on the controls: this script cannot tell whether a controlled input kept the value,
  // because the framework re-renders after it returns. build_fill_verify_js reads back and unstamps.
  return { __proto__: null, filled };
})()"""


def build_fill_verify_js(fills: list[dict[str, Any]], nonce: str = "", *, expected_origin: str,
                         unstamp: bool = True, frames: bool = False) -> str:
    """Build a JS expression that reads the filled controls back and removes the inspection stamps.

    It carries every expected value (the password too), so it opens with the fill script's origin
    guard: on a page that left ``expected_origin`` it returns ``{"refused": "origin_changed"}`` before
    any value is referenced. On the bound origin the page already holds the value it was typed, so
    comparing in the clear there exposes nothing new.

    The fill script's count is a claim about the write; this is the claim about the page. Called one
    turn of the event loop later, it catches a framework that reverted the value, a field that was
    re-rendered (stamp gone) and a partial write. Returns counts only — no value leaves the page.

    ``unstamp=False`` keeps the inspection stamps: the trusted-typing path verifies ONE field
    between two ``Input.insertText`` calls and must still find the next field by its stamp.

    A ``<select>`` holds the value when its selected option matches it the way the fill script
    picks options. A text control holds it when it reads back exactly — except that a value made only
    of digits and separators also holds it when a display mask reformatted it without changing what
    it says: a card number or postal code with the same digits regrouped (``4111 1111 …``), a phone
    number with the same digits and the same leading ``+`` (``(555) 123-4567``), an expiry with the
    same month and year (``7/29`` for ``07/29``; ``1/203`` is another date). A dropped or added digit,
    any letter, and every other token (passwords, usernames, CVC) stay exact.
    """
    payload = json.dumps(
        [{"index": f["index"], "token": f.get("token", "current-password"), "value": f["value"]} for f in fills]
    )
    return (_guarded(_VERIFY_JS_TEMPLATE, expected_origin).replace("__ROOTS__", _roots_js(frames))
            .replace("__OPTION_MATCH__", _OPTION_MATCH_JS)
            .replace("__FILLS__", payload).replace("__NONCE__", json.dumps(nonce))
            .replace("__UNSTAMP__", "true" if unstamp else "false"))


def build_focus_js(fills: list[dict[str, Any]], nonce: str = "", *, expected_origin: str,
                   refocus: bool = True, frames: bool = False) -> str:
    """Build a JS expression that focuses ONE stamped field and asserts it really holds focus.

    ``Input.insertText`` types into whatever element currently has focus, so the caller MUST
    know which element that is before typing a secret into it. This script focuses the element
    stamped ``data-hermes-vault-slot-<nonce>="<index>"`` and only reports success when
    ``document.activeElement`` IS that element — a page that moves focus (a re-render, a modal,
    an autofocus elsewhere) is refused instead of receiving the secret.

    Focus is read through open shadow roots (a focused input inside a component reports its HOST as
    ``document.activeElement``), the same roots the inspection and fill scripts reach.
    ``refocus=False`` only asserts: between the keys of one field the page must not have moved focus,
    and pulling it back would hide that it did. The fill script's origin guard runs first: the next
    keystroke goes wherever focus is, so focus is only vouched for on ``expected_origin``.

    Takes the same ``fills`` shape as :func:`build_fill_js` but is meant for exactly one field, and
    never a password: a password goes by :func:`build_fill_js` on its stamped control, not by keystroke.

    ``frames=True`` (a card fill, typed so the site's own validators register it): the field may sit
    in a same-origin child frame, and focus is followed into such frames as it is into shadow roots.
    Only a frame that could take the focus refuses then: a rendered frame the script cannot see into
    (another origin, ``<object>``, ``<embed>``, ``<fencedframe>``). A same-origin frame is searched instead
    (a frame inside it is checked the same way), and a frame that is not rendered (``display: none``)
    cannot hold focus.
    Returns (by value): ``{"focused": <index>}`` or
    ``{"refused": "focus_lost", "tag": <tag>, "found": <active tag or null>}`` /
    ``{"refused": "not_found"}`` / ``{"refused": "origin_changed"}`` /
    ``{"refused": "frame_on_page"}`` (a frame can take focus before the keystroke lands).
    """
    payload = json.dumps(
        [{"index": f["index"], "token": f.get("token", "current-password")} for f in fills]
    )
    return (_guarded(_FOCUS_JS_TEMPLATE, expected_origin).replace("__ROOTS__", _roots_js(frames))
            .replace("__FILLS__", payload).replace("__NONCE__", json.dumps(nonce))
            .replace("__REFOCUS__", "true" if refocus else "false"))


_FOCUS_JS_TEMPLATE = """(() => {
__ORIGIN_GUARD__
  const fills = __FILLS__;
  const nonce = __NONCE__;
  const slot = "data-hermes-vault-slot-" + nonce;
  const f = fills[0];
  if (!f) return { __proto__: null, refused: "not_found" };
__ROOTS__
  const find = (selector) => roots.flatMap((r) => Array.from(r.querySelectorAll(selector)));
  const el = find("[" + slot + '="' + f.index + '"]')[0];
  if (!el) return { __proto__: null, refused: "not_found" };
  // Selecting the field's text makes the next Input.insertText replace a prefilled value, not prefix it.
  if (__REFOCUS__) { try { el.focus(); el.select(); } catch (e) { /* focus can throw on a detached node */ } }
  let active = document.activeElement;
  for (;;) {
    if (active && active.shadowRoot && active.shadowRoot.activeElement) { active = active.shadowRoot.activeElement; continue; }
    // A focused same-origin frame reports its <iframe> as the active element; its document says what is focused.
    const inner = frames && active ? sameOriginDocument(active) : null;
    if (inner && inner.activeElement) { active = inner.activeElement; continue; }
    break;
  }
  if (active !== el) return { __proto__: null, refused: "focus_lost", tag: el.tagName, found: active ? active.tagName : null };
  // A frame runs in its own process and can take focus between this check and the keystroke, which
  // Input.insertText then types into the frame's document: another origin. With frames, a same-origin
  // frame is searched the same way and a frame with no box (display: none) cannot take focus; every
  // other frame still refuses. Walked afresh, after the focus call: a focus handler can add a frame.
  // (A frame in a closed shadow root is out of every page script's sight: the card fill compares the
  // browser's own frame listing with what the scripts see before each field, ``_card_frames_clear``.)
  const frameTags = ["IFRAME", "FRAME", "OBJECT", "EMBED", "FENCEDFRAME"];
  const rendered = (e) => typeof e.getClientRects !== "function" || e.getClientRects().length !== 0;
  const mayTakeFocus = (r) => Array.from(r.querySelectorAll("*")).some((e) => {
    if (e.shadowRoot && mayTakeFocus(e.shadowRoot)) return true;
    if (!frameTags.includes(e.tagName)) return false;
    if (!frames) return true;
    const inner = sameOriginDocument(e);
    return inner ? mayTakeFocus(inner) : rendered(e);
  });
  if (mayTakeFocus(document)) return { __proto__: null, refused: "frame_on_page" };
  return { __proto__: null, focused: f.index };
})()"""


def build_origin_check_js(expected_origin: str) -> str:
    """Build a JS expression that asserts the page's origin inside the page itself.

    The trusted-typing path writes through CDP, outside any page script, so it needs the same
    in-page origin assertion the JS fill path has: if the page navigated between the origin
    pre-check and the keystrokes, nothing is typed.
    """
    return ("(() => { if (window.location.origin !== " + json.dumps(expected_origin) + ") "
            "return { __proto__: null, refused: 'origin_changed', found: window.location.origin }; "
            "return { __proto__: null, ok: true }; })()")


def build_unstamp_js(nonce: str) -> str:
    """Build a JS expression that removes the stamps of the inspection ``nonce`` from the page.

    Every operation removes its own stamps when it ends (a read-back, enter_code, an abort): a stamp
    left behind would let a later read address the control the fill just targeted. Another
    operation's stamps on the same tab are left alone: it is still using them. Same-origin child
    frames are always swept: a checkout fill stamps there, and removing a stamp is harmless.
    """
    return ("(() => { const slot = " + json.dumps(f"{INSPECTION_STAMP_ATTR}-{nonce}") + ";\n" + _roots_js(True)
            + "\n const find = (s) => roots.flatMap((r) => Array.from(r.querySelectorAll(s))); "
            "find('[' + slot + ']').forEach((n) => n.removeAttribute(slot)); "
            "return { __proto__: null, unstamped: true }; })()")


_CLEAR_JS_TEMPLATE = """(() => {
__ORIGIN_GUARD__
  const fills = __FILLS__;
  const nonce = __NONCE__;
  const slot = "data-hermes-vault-slot-" + nonce;
__ROOTS__
  const find = (selector) => roots.flatMap((r) => Array.from(r.querySelectorAll(selector)));
  let cleared = 0;
  for (const f of fills) {
    const el = find("[" + slot + '="' + f.index + '"]')[0];
    if (!el) continue;
    if (el.tagName === "SELECT") continue;
    const proto = el.tagName === "TEXTAREA" ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
    const setter = Object.getOwnPropertyDescriptor(proto, "value");
    if (setter && setter.set) setter.set.call(el, ""); else el.value = "";
    el.dispatchEvent(new InputEvent("input", { bubbles: true, composed: true, data: "", inputType: "deleteContentBackward" }));
    el.dispatchEvent(new Event("change", { bubbles: true }));
    cleared += 1;
  }
  return { __proto__: null, cleared };
})()"""


def build_clear_js(fills: list[dict[str, Any]], nonce: str = "", *, expected_origin: str,
                   frames: bool = False) -> str:
    """Build a JS expression that empties stamped text controls so they can be typed again.

    A trusted bulk insert can land the wrong value in a field with an input mask (a phone number,
    a date, a card): the mask drops or reformats characters as they stream in. The fill then reads
    a mismatch, clears the field and retypes it key by key. Clearing goes through the native value
    setter plus an ``input`` event carrying ``data: ""`` so a controlled input ends up consistent
    with an empty field instead of holding a value its state does not know about. Like every
    script of a fill it acts only on ``expected_origin``.
    """
    payload = json.dumps([{"index": f["index"]} for f in fills])
    return (_guarded(_CLEAR_JS_TEMPLATE, expected_origin).replace("__ROOTS__", _roots_js(frames))
            .replace("__FILLS__", payload)
            .replace("__NONCE__", json.dumps(nonce)))


# The submit control ``enter_code`` may press after the code is in, found from the first code box: in a
# <form>, the one rendered button of that form (or tied to it by ``form=``) that says verify/submit/confirm,
# else the one that says continue/next/done/ok/send ("Send code again" beside "Verify" is not a second
# candidate); in a widget with no form, the one such button in the
# nearest enclosing element that has any. Two candidates at the same level press nothing, and nothing
# outside the code's own form is ever a candidate. The button found is stamped ``slot="submit"`` under the
# operation's own nonce and its label returned (cut to 40 characters; no value ever comes back). The press
# clicks the one element carrying that stamp, only while it is rendered, enabled and still says the label
# the user agreed to; the stamp is removed with it (and with the operation's other stamps).
_SUBMIT_JS_TEMPLATE = r"""(() => {
__ORIGIN_GUARD__
  const fills = __FILLS__;
  const nonce = __NONCE__;
  const press = __PRESS__;
  const agreed = __LABEL__;
  const slot = "data-hermes-vault-slot-" + nonce;
__ROOTS__
  const find = (selector) => roots.flatMap((r) => Array.from(r.querySelectorAll(selector)));
  const shown = (e) => { const st = getComputedStyle(e); return st.display !== "none" && st.visibility !== "hidden" && e.getClientRects().length !== 0; };
  const enabled = (e) => !e.disabled && e.getAttribute("aria-disabled") !== "true";
  const clean = (t) => String(t || "").replace(/\s+/g, " ").trim();
  const labelOf = (e) => (clean(e.tagName === "INPUT" ? e.value : e.innerText) || clean(e.getAttribute("aria-label"))).slice(0, 40);
  if (press) {
    const stamped = find("[" + slot + '="submit"]');
    if (stamped.length !== 1) return { __proto__: null, pressed: false, reason: "not_found" };
    const b = stamped[0];
    b.removeAttribute(slot);
    if (!shown(b) || !enabled(b)) return { __proto__: null, pressed: false, reason: "disabled" };
    if (labelOf(b) !== agreed) return { __proto__: null, pressed: false, reason: "changed" };
    b.click();
    return { __proto__: null, pressed: true };
  }
  const first = fills.length ? find("[" + slot + '="' + fills[0].index + '"]')[0] : null;
  if (!first) return { __proto__: null, found: false };
  // A word that submits the code outranks one that may also mean something else ("Send code again").
  const ranks = [/\b(verify|submit|confirm)\b/i, /\b(continue|next|done|ok|send)\b/i];
  const sel = "button, input[type=submit], input[type=button], [role=button]";
  const candidates = (list) => {
    const shownList = list.filter(shown);
    for (const words of ranks) {
      const hits = shownList.filter((b) => words.test(labelOf(b)));
      if (hits.length) return hits;
    }
    return [];
  };
  let found = [];
  if (first.form) {
    const own = Array.from(first.form.querySelectorAll(sel));
    const tied = first.form.id ? Array.from(first.ownerDocument.querySelectorAll(sel)).filter((b) => b.getAttribute("form") === first.form.id) : [];
    found = candidates(Array.from(new Set([...own, ...tied])));
  } else {
    // An outer scope holds everything an inner one does: the nearest scope with a candidate decides.
    for (let scope = first.parentElement, depth = 0; scope && depth < 8; depth += 1, scope = scope.parentElement) {
      found = candidates(Array.from(scope.querySelectorAll(sel)));
      if (found.length) break;
    }
  }
  // A look again (the button was still disabled) re-stamps: only the button found now carries the stamp.
  find("[" + slot + '="submit"]').forEach((b) => b.removeAttribute(slot));
  if (found.length !== 1) return { __proto__: null, found: false };
  const pick = found[0];
  pick.setAttribute(slot, "submit");
  return { __proto__: null, found: true, label: labelOf(pick), enabled: enabled(pick) };
})()"""


def build_code_submit_js(fills: list[dict[str, Any]], nonce: str, *, expected_origin: str, frames: bool = False,
                         press: bool = False, label: str = "") -> str:
    """Find (``press=False``) or press (``press=True``) the submit button beside the stamped code boxes.

    Finding returns ``{"found": false}`` or ``{"found": true, "label", "enabled"}`` and stamps the button;
    pressing clicks only that stamped button, if it is still rendered, enabled and labelled ``label`` (the
    label the user agreed to), and returns ``{"pressed": true}`` or ``{"pressed": false, "reason"}``. Both
    open with the origin guard: a page that navigated is refused."""
    payload = json.dumps([{"index": f["index"]} for f in fills])
    return (_guarded(_SUBMIT_JS_TEMPLATE, expected_origin).replace("__ROOTS__", _roots_js(frames))
            .replace("__FILLS__", payload).replace("__NONCE__", json.dumps(nonce))
            .replace("__PRESS__", "true" if press else "false").replace("__LABEL__", json.dumps(label)))


# What the page says, for ``enter_code`` to report the page's own answer after a code went in ("Your
# payment method is verified", "That code is incorrect"): the rendered text of the document and of its
# same-origin frames, only while the document is still on the origin the code went to (a page that went
# elsewhere answers nothing). Never an input's value (``innerText`` has none).
_VISIBLE_TEXT_JS_TEMPLATE = """(() => {
__ORIGIN_GUARD__
  const texts = [];
  const add = (doc) => { try { if (doc && doc.body) texts.push(String(doc.body.innerText || "")); } catch (_) { /* gone */ } };
  add(document);
  for (const e of document.querySelectorAll("iframe, frame")) {
    try { if (e.contentWindow.location.origin === window.location.origin) add(e.contentDocument); } catch (_) { /* other origin */ }
  }
  return { __proto__: null, text: texts.join("\\n").slice(0, 20000) };
})()"""


def build_visible_text_js(expected_origin: str) -> str:
    """``{"text"}``: the rendered text of the page (and its same-origin frames) on ``expected_origin``, or
    ``{"refused": "origin_changed"}`` once the document is on another origin."""
    return _guarded(_VISIBLE_TEXT_JS_TEMPLATE, expected_origin)


_VERIFY_JS_TEMPLATE = r"""(() => {
__ORIGIN_GUARD__
  const fills = __FILLS__;
  const nonce = __NONCE__;
  const slot = "data-hermes-vault-slot-" + nonce;
__ROOTS__
  const find = (selector) => roots.flatMap((r) => Array.from(r.querySelectorAll(selector)));
__OPTION_MATCH__
  const digitsAndSeparators = (v) => /^[\d\s()+\-./]*$/.test(v) && /\d/.test(v);
  const digits = (v) => v.replace(/\D/g, "");
  const groups = (v) => v.match(/\d+/g) || [];
  const sameDigits = (want, shown) => digits(want) === digits(shown);
  const international = (v) => /^\s*\(?\s*\+/.test(v);
  // A + belongs to a number only as its leading character: one anywhere else is not formatting.
  const plusOnlyLeads = (v) => (v.match(/\+/g) || []).length === (international(v) ? 1 : 0);
  // Per token: when a display mask's rewrite still says the same thing.
  const sameMeaning = {
    "cc-number": sameDigits,
    "postal-code": sameDigits,
    // The + is part of the number: 15551234567 dials somewhere else than +15551234567. A mask may
    // put the country code in parentheses, "(+48) 600 ...", so the + may follow one "(".
    "tel": (want, shown) => plusOnlyLeads(want) && plusOnlyLeads(shown)
      && international(want) === international(shown) && sameDigits(want, shown),
    // Month and year stay two numbers (1/203 is not 12/03); a mask may drop the month's leading
    // zero (7/29) or the separator (0729), never move a digit across it.
    "cc-exp": (want, shown) => {
      const w = groups(want), g = groups(shown);
      if (g.length === 1) return g[0] === digits(want);
      return g.length === w.length && w.every((part, i) => Number(part) === Number(g[i]));
    },
  };
  const holds = (f, shown) => {
    const want = String(f.value);
    if (shown === want) return true;
    const same = sameMeaning[f.token];
    return Boolean(same) && digitsAndSeparators(want) && digitsAndSeparators(shown) && same(want, shown);
  };
  let landed = 0;
  let reverted = 0;
  const missing = [];
  for (const f of fills) {
    const el = find("[" + slot + '="' + f.index + '"]')[0];
    if (!el) { missing.push(f.index); continue; }
    if (el.tagName === "SELECT") {
      const selected = el.options[el.selectedIndex];
      if (selected && optionMatches(selected, f.value, f.token)) landed += 1; else reverted += 1;
      continue;
    }
    if (holds(f, String(el.value))) landed += 1; else reverted += 1;
  }
  if (__UNSTAMP__) find("[" + slot + "]").forEach((n) => n.removeAttribute(slot));
  return { __proto__: null, landed, reverted, missing };
})()"""
