"""Tests of number parsing and parameter name normalisation.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

import math

import pytest

from energy_technology_catalogs.sources.parsing import (
    MangledNumber,
    normalize_parameter_name,
    parse_german_number,
    restore_decimal_point,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("3,25", 3.25),
        ("42", 42.0),
        (" 7,5 ", 7.5),
        ("-0,2", -0.2),
        ("12 500", 12500.0),
        ("1 234 567,5", 1234567.5),
        ("1.234,5", 1234.5),
        ("12\u00a0500", 12500.0),
        ("12\u202f500", 12500.0),
    ],
)
def test_parses_numbers(text, expected):
    assert parse_german_number(text) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("text", [None, "", "  ", "-", "k. A."])
def test_missing_is_nan(text):
    assert math.isnan(parse_german_number(text))


@pytest.mark.parametrize("text", ["11 222 333 444", "1 222 333 444 555 666"])
def test_mangled_raises(text):
    with pytest.raises(MangledNumber) as error:
        parse_german_number(text)
    assert error.value.text == text


@pytest.mark.parametrize("text", ["10 bis 20", "ab 1.000", "Stahl bis 16 bar"])
def test_text_raises_value_error(text):
    with pytest.raises(ValueError):
        parse_german_number(text)


def test_restore_decimal_point():
    assert restore_decimal_point("11 222 333 444", 4) == "1122,2333444"
    assert restore_decimal_point("11 222 333 444", 0) == "0,11222333444"
    # trailing zeros dropped
    assert restore_decimal_point("11 222 333 400", 5) == "11222,3334"


@pytest.mark.parametrize(
    ("text", "key"),
    [
        ("Parameter a", "parameter_a"),
        ("Parameter b", "parameter_b"),
        ("Investitionskosten gesamt", "investment_total"),
        ("     davon Installationskosten", "installation_share"),
        ("davon Installationskosten", "installation_share"),
        ("Jährliche Fixkosten O&", "fixed_om"),
        ("Jährliche Fixkosten O&M", "fixed_om"),
        ("Lebensdauer", "lifetime"),
        ("Thermische Leistung", "size"),
        ("Anlagen-Nennleistung", "size"),
        ("Leistung", "size"),
        ("Max. Durchflussleistung", "size"),
        ("Speichervolumen des Wärmespeicher", "size"),
        ("Speichervolumen des Wärmespeichers", "size"),
        ("Kollektoraperturfläch", "size"),
        (" Kollektoraperturfläche ", "size"),
    ],
)
def test_normalizes_known_names(text, key):
    assert normalize_parameter_name(text) == key


def test_unknown_name_is_returned_stripped():
    assert normalize_parameter_name("  Wirkungsgrad ") == "Wirkungsgrad"
    assert normalize_parameter_name(None) == ""
    assert (
        normalize_parameter_name("Jährliche Fixkosten O&M hoc")
        == "Jährliche Fixkosten O&M hoc"
    )
    assert normalize_parameter_name("Elektrische Leistung") == "Elektrische Leistung"
