"""A card's expiry is written in the form each field takes (``select_checkout_fills``).

Google Payments' year box holds two characters; the saved year 2029 written into it read "Year is too far
into the future". Each case is the field a site shows and the value the fill must put there.
"""

from __future__ import annotations

import pytest

from agent.vault_login_classifier import LoginControl, classify_checkout_control, select_checkout_fills
from agent.vault_store import PAYMENT_FIELDS

CARD = {"card_number": "4111111111111111", "exp_month": "7", "exp_year": "2029", "cvc": "987"}


def _control(index, autocomplete="", *, label="", name="", type_="text", max_length=None):
    raw = {"autocomplete": autocomplete, "formIndex": 0, "index": index, "label": label, "name": name, "type": type_}
    if max_length is not None:
        raw["maxLength"] = max_length
    return classify_checkout_control(LoginControl.from_dict(raw))


def _values(controls, secret=CARD):
    return {f["token"]: f["value"] for f in select_checkout_fills(controls, secret, PAYMENT_FIELDS)}


@pytest.mark.parametrize("year_field, expected", [
    ({"max_length": 2}, "29"),                                   # Google Payments: maxlength 2
    ({"label": "YY"}, "29"),
    ({"label": "Expiry year (YY)", "max_length": 4}, "29"),      # says YY: a mask may allow more
    ({"label": "YYYY"}, "2029"),
    ({"label": "YYYY", "max_length": 2}, "29"),                  # cannot hold four whatever it says
    ({}, "2029"),                                                # says nothing: the year as saved
])
def test_a_separate_year_field_gets_the_year_in_its_own_form(year_field, expected):
    controls = [_control(0, "cc-number"), _control(1, "cc-exp-month"), _control(2, "cc-exp-year", **year_field)]
    assert _values(controls)["cc-exp-year"] == expected


@pytest.mark.parametrize("year_field", [{"label": "YYYY"}, {"max_length": 4}, {"label": "Expiration year", "max_length": 4}])
def test_a_two_digit_saved_year_fills_a_four_digit_field(year_field):
    controls = [_control(0, "cc-exp-month"), _control(1, "cc-exp-year", **year_field)]
    assert _values(controls, {**CARD, "exp_year": "29"})["cc-exp-year"] == "2029"


def test_a_year_field_that_says_nothing_keeps_a_two_digit_saved_year():
    controls = [_control(0, "cc-exp-month"), _control(1, "cc-exp-year")]
    assert _values(controls, {**CARD, "exp_year": "29"})["cc-exp-year"] == "29"


@pytest.mark.parametrize("month_field, expected", [
    ({"max_length": 2}, "07"), ({"label": "MM"}, "07"), ({"type_": "select"}, "07"), ({}, "7"),
])
def test_a_month_field_gets_the_padded_month_when_it_asks(month_field, expected):
    controls = [_control(0, "cc-exp-month", **month_field), _control(1, "cc-exp-year")]
    assert _values(controls)["cc-exp-month"] == expected


@pytest.mark.parametrize("field, expected", [
    ({"label": "MM / YY"}, "07/29"),                             # Stripe-style placeholder
    ({}, "07/29"),
    ({"max_length": 5}, "07/29"),
    ({"label": "MM/YYYY"}, "07/2029"),
    ({"label": "MM/YYYY", "max_length": 5}, "07/29"),           # no room for four digits
    ({"max_length": 4}, "0729"),                                 # no room for the separator
    ({"label": "MMYY"}, "0729"),
    ({"label": "MMYYYY"}, "072029"),
    ({"label": "MMYYYY", "max_length": 6}, "072029"),
    ({"label": "MMYYYY", "max_length": 5}, "0729"),             # no room for four digits, no separator
])
def test_a_combined_field_gets_month_and_year_in_its_form(field, expected):
    controls = [_control(0, "cc-number"), _control(1, "cc-exp", **field)]
    values = _values(controls)
    assert values["cc-exp"] == expected
    assert "cc-exp-month" not in values and "cc-exp-year" not in values
