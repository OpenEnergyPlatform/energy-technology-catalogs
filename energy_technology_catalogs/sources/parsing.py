"""Parsing of numbers and parameter names in catalog tables.

Catalog tables on the Open Energy Platform hold their values as German text:
decimal comma (``9,99``), optional thousands grouping by a space, a
no-break space (U+00A0) or a narrow no-break space (U+202F), a dot as
thousands separator only together with a decimal comma (``1.234,5``) and
``k. A.`` or ``-`` for missing values.

Some values lost their decimal point on upload: the digits are intact but
were grouped in threes, e.g. ``11 222 333 444`` for ``1122,2333444``. Such a
value has four or more digit groups and no comma; it cannot be told apart
from a very large integer, so :func:`parse_german_number` refuses it with
:class:`MangledNumber` instead of guessing. :func:`restore_decimal_point`
re-places the decimal point once the number of integer digits is known from
an independent check.

Parameter names of the catalog rows are mapped to short canonical keys by
:func:`normalize_parameter_name`.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import math
import re


PARAMETER_A = "parameter_a"
"""Key of the coefficient ``a`` of the catalog's power law."""
PARAMETER_B = "parameter_b"
"""Key of the exponent parameter ``b`` of the catalog's power law."""
INVESTMENT_TOTAL = "investment_total"
"""Key of the total investment cost of a support point."""
INSTALLATION_SHARE = "installation_share"
"""Key of the share of installation cost in the total investment."""
FIXED_OM = "fixed_om"
"""Key of the annual fixed operation and maintenance cost."""
LIFETIME = "lifetime"
"""Key of the technical lifetime."""
SIZE = "size"
"""Key of the size of a support point (power, volume, area or flow)."""

_PARAMETER_NAMES: dict[str, str] = {
    "Parameter a": PARAMETER_A,
    "Parameter b": PARAMETER_B,
    "Investitionskosten gesamt": INVESTMENT_TOTAL,
    "davon Installationskosten": INSTALLATION_SHARE,
    "Jährliche Fixkosten O&": FIXED_OM,
    "Jährliche Fixkosten O&M": FIXED_OM,
    "Lebensdauer": LIFETIME,
    "Thermische Leistung": SIZE,
    "Anlagen-Nennleistung": SIZE,
    "Leistung": SIZE,
    "Max. Durchflussleistung": SIZE,
    "Speichervolumen des Wärmespeicher": SIZE,
    "Speichervolumen des Wärmespeichers": SIZE,
    "Kollektoraperturfläch": SIZE,
    "Kollektoraperturfläche": SIZE,
}
"""Exact parameter names of the catalog rows (stripped) and their keys.

The table truncates some names (``Jährliche Fixkosten O&``,
``Kollektoraperturfläch``); both spellings are listed.
"""

_MISSING = frozenset({"", "-", "k. A."})
"""Texts that stand for a missing value."""

_SEP = "[ \u00a0\u202f]"
"""Characters that group digits."""

_MANGLED = re.compile(rf"\d{{1,3}}(?:{_SEP}\d{{3}}){{3,}}")
"""Four or more digit groups without a comma: decimal point lost."""

_SPACE_GROUPED = re.compile(rf"-?\d{{1,3}}(?:{_SEP}\d{{3}}){{1,2}}(?:,\d+)?")
"""Two or three digit groups separated by spaces, optional decimal comma."""

_DOT_GROUPED = re.compile(r"-?\d{1,3}(?:\.\d{3})+,\d+")
"""Dot as thousands separator, only together with a decimal comma."""

_PLAIN = re.compile(r"-?\d+(?:,\d+)?")
"""Integer or decimal-comma number without grouping."""


class MangledNumber(ValueError):
    """A number whose decimal point was lost (four or more digit groups).

    :param text: The offending text, unchanged.
    """

    def __init__(self, text: str) -> None:
        super().__init__(f"number lost its decimal point: {text!r}")
        self.text = text


def parse_german_number(text: str | None) -> float:
    """Parse a number written in German notation.

    :param text: Text of the value, e.g. ``"9,99"``, ``"12 500"``,
        ``"1.234,5"`` or ``"k. A."``; ``None`` for an empty cell.
    :return: The value as float (unit as in the source row); ``nan`` for a
        missing value (``None``, empty, ``"-"``, ``"k. A."``).
    :raises MangledNumber: If the text has four or more digit groups and no
        comma (decimal point lost on upload).
    :raises ValueError: If the text is not a number, including a dot without
        a decimal comma (ambiguous between decimal and thousands separator).
    """
    if text is None:
        return math.nan
    stripped = text.strip()
    if stripped in _MISSING:
        return math.nan
    if _MANGLED.fullmatch(stripped):
        raise MangledNumber(text)
    if _SPACE_GROUPED.fullmatch(stripped):
        stripped = re.sub(_SEP, "", stripped)
    elif _DOT_GROUPED.fullmatch(stripped):
        stripped = stripped.replace(".", "")
    elif not _PLAIN.fullmatch(stripped):
        raise ValueError(f"not a number: {text!r}")
    return float(stripped.replace(",", "."))


def restore_decimal_point(text: str, integer_digits: int) -> str:
    """Re-place the decimal point of a mangled number.

    The digit groups are joined and a decimal comma is put after the first
    ``integer_digits`` digits; trailing zeros of the fraction and a trailing
    comma are dropped.

    :param text: Mangled text, digit groups separated by spaces, e.g.
        ``"11 222 333 444"``.
    :param integer_digits: Number of digits before the decimal comma, from
        0 (result starts with ``"0,"``) to the number of digits.
    :return: The restored number in German notation, e.g. ``"1122,2333444"``.
    :raises ValueError: If the text holds anything but digits and group
        separators, or ``integer_digits`` is out of range.
    """
    digits = re.sub(_SEP, "", text.strip())
    if not digits.isdigit():
        raise ValueError(f"not a digit sequence: {text!r}")
    if not 0 <= integer_digits <= len(digits):
        raise ValueError(
            f"integer_digits must be between 0 and {len(digits)}, got {integer_digits}"
        )
    integer = digits[:integer_digits] or "0"
    fraction = digits[integer_digits:].rstrip("0")
    return f"{integer},{fraction}".rstrip(",")


def normalize_parameter_name(text: str | None) -> str:
    """Map a parameter name of a catalog row to its canonical key.

    :param text: Parameter name as delivered, possibly with leading or
        trailing blanks; ``None`` for an empty cell.
    :return: One of the keys :data:`PARAMETER_A`, :data:`PARAMETER_B`,
        :data:`INVESTMENT_TOTAL`, :data:`INSTALLATION_SHARE`,
        :data:`FIXED_OM`, :data:`LIFETIME`, :data:`SIZE` for a known name,
        otherwise the stripped text (``""`` for ``None``).
    """
    if text is None:
        return ""
    stripped = text.strip()
    return _PARAMETER_NAMES.get(stripped, stripped)
