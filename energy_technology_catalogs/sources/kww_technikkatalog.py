"""Adapter for the KWW-Technikkatalog Wärmeplanung on the OEP.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT

The OEP table ``kww_technikkatalog_waermeplanung`` holds the catalog in long
format, one value per row and all values as German text. For the cost
functions the adapter reads seven parameters (:data:`ADAPTER_PARAMETERS`):
the cost curve parameters ``a`` and ``b`` per investment year and, for 2026
only, support points grouped by the catalog column ``dimensionierung``. A
group holds the size row (thermal power, volume, area or flow), the total
investment, the share of installation, the annual fixed O&M cost and the
lifetime of one support point.

Conversion per technology (catalog names are joined to one technology by the
mapping file ``data/kww_technikkatalog_mapping.csv``):

- size of a support point: the value of the group's size row whose unit
  equals the group's ``dimensionierungseinheit``, times the factor ``k`` of
  :func:`~energy_technology_catalogs.sources.units.normalize_size_unit`;
  without such a row the group label ``dimensionierung`` (info issue);
- investment cost: ``PowerLaw(0, a, b)`` on the absolute basis for every
  year with both parameters; the catalog gives ``a`` and ``b`` for the size
  in the normalised unit, so they are used unchanged. Without any ``a``/``b``
  a power law through the origin is fitted to the 2026 support points;
- size range: smallest and largest support point;
- installation share: constant if all support values are equal, otherwise
  piecewise linear through the support points; not used (warning issue) if
  a value leaves ``[0, 1)``;
- fixed O&M: piecewise linear through the support points (EUR/a over size,
  absolute basis), ``None`` with fewer than two distinct sizes;
- lifetime and relative uncertainty: first value of the support points.

Share, O&M, lifetime, size range and uncertainty are the same for all years
of a technology. The function of 2026 is checked against every support point
(deviation above :data:`VALIDATION_REL_TOL` gives a warning issue). Bad data
never raise: they give
:class:`~energy_technology_catalogs.sources.base.ConversionIssue` objects,
and an error issue means that no function was built for that technology.
"""

from __future__ import annotations

import csv
import dataclasses
import logging
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, get_args

import numpy as np
import pandas as pd

from energy_technology_catalogs.costs.core import (
    CostBasis,
    CostFunction,
    TechnologyType,
)
from energy_technology_catalogs.costs.fitting import fit_cost_form
from energy_technology_catalogs.costs.forms import (
    Constant,
    CostForm,
    PiecewiseLinear,
    PowerLaw,
)
from energy_technology_catalogs.sources.base import (
    ConversionIssue,
    ConversionResult,
    Severity,
    SourceMode,
)
from energy_technology_catalogs.sources.oep import OEPClient, OEPUnavailable
from energy_technology_catalogs.sources.parsing import (
    FIXED_OM,
    INSTALLATION_SHARE,
    INVESTMENT_TOTAL,
    LIFETIME,
    PARAMETER_A,
    PARAMETER_B,
    SIZE,
    MangledNumber,
    normalize_parameter_name,
    parse_german_number,
)
from energy_technology_catalogs.sources.units import UnknownUnit, normalize_size_unit


logger = logging.getLogger(__name__)

KWW_TABLE = "kww_technikkatalog_waermeplanung"
"""Name of the catalog table on the OEP."""

KWW_SOURCE = (
    "Deutsche Energie-Agentur (dena, 2026): KWW-Technikkatalog Wärmeplanung. "
    "Version 1.1. Berlin."
)
"""Source of the cost functions."""

KWW_ATTRIBUTION: dict[str, str] = {
    "title": "KWW-Technikkatalog Wärmeplanung, Version 1.1",
    "license": "CC-BY-4.0",
    "attribution": (
        "Daten: KWW-Technikkatalog Wärmeplanung, Version 1.1 (08/2026), "
        "J. Bosse, A. Fahning, V. Fried, D. Jessen, K. Prewitz, R. Schmid, "
        "R. Schönnagel; Hrsg.: dena / KWW; Nutzungsrechteinhaber: BMWE; "
        "CC BY 4.0; Änderungen: Auszug der Zeilen, aus denen die "
        "Kostenfunktionen gebildet werden, Werte unverändert."
    ),
    "url": f"https://openenergyplatform.org/api/v0/tables/{KWW_TABLE}/",
}
"""Title, SPDX license identifier, attribution text and address of the
catalog table; to be shown wherever the catalog data or cost functions
derived from them are passed on."""

KWW_PRICE_YEAR = 2026
"""Price base of all cost values of the catalog."""

SUPPORT_YEAR = 2026
"""Year of the support point rows."""

RAW_COLUMNS = (
    "id",
    "uid",
    "technologie",
    "dimensionierung",
    "dimensionierungseinheit",
    "parameter",
    "jahr",
    "wert",
    "einheit",
    "unsicherheit",
    "quellen",
    "anmerkungen",
)
"""Columns the adapter needs in the raw rows."""

ADAPTER_PARAMETERS = (
    PARAMETER_A,
    PARAMETER_B,
    INVESTMENT_TOTAL,
    INSTALLATION_SHARE,
    FIXED_OM,
    LIFETIME,
    SIZE,
)
"""Canonical keys of the parameters the adapter reads."""

MAPPING_COLUMNS = ("technologie", "technology", "technology_type", "include", "note")
"""Columns of the mapping file."""

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
"""Data folder of the package."""

DEFAULT_SNAPSHOT_PATH = DATA_DIR / "kww_technikkatalog_waermeplanung_v1_1.csv"
"""Snapshot of the cost rows of the OEP table."""

DEFAULT_MAPPING_PATH = DATA_DIR / "kww_technikkatalog_mapping.csv"
"""Mapping of catalog technology names to cost function technologies."""

UPDATE_SCRIPT = "tools/update_kww_snapshot.py"
"""Maintainer script that writes the snapshot."""

VALIDATION_REL_TOL = 0.10
"""Largest relative deviation of the 2026 function from a support point
without a warning issue (dimensionless)."""

SHARE_UNIT = "%"
"""Unit of the installation share rows."""

OM_UNITS = frozenset({"€/a", "€"})
"""Accepted units of the fixed O&M rows (some rows omit ``/a``)."""

_EQUAL_REL_TOL = 1e-9
"""Relative tolerance under which support values count as equal."""

_THROUGH_ORIGIN = {"offset": 0.0}
"""Fixed parameter of the investment cost fit: no offset."""


@dataclass(frozen=True)
class MappingEntry:
    """One row of the mapping file.

    :param technologie: Technology name in the catalog table.
    :param technology: Technology name of the cost functions.
    :param technology_type: Member of
        :class:`~energy_technology_catalogs.costs.TechnologyType`.
    :param include: Whether cost functions are built for it.
    :param note: Free text.
    """

    technologie: str
    technology: str
    technology_type: TechnologyType
    include: bool
    note: str


def read_mapping(path: Path) -> dict[str, MappingEntry]:
    """Read a mapping file.

    The file is ``;``-separated UTF-8 with the columns of
    :data:`MAPPING_COLUMNS`; lines starting with ``#`` are comments.

    :param path: Path of the mapping file.
    :return: Entries by catalog technology name.
    :raises ValueError: If the header differs from :data:`MAPPING_COLUMNS`,
        a row has not exactly five fields, an ``include`` is not ``true`` or
        ``false``, a technology type is unknown, a catalog name repeats, or
        one technology is given two technology types.
    """
    with path.open(encoding="utf-8-sig") as file:
        lines = [line for line in file if line.strip() and not line.startswith("#")]
    rows = list(csv.reader(lines, delimiter=";"))
    if not rows or tuple(field.strip() for field in rows[0]) != MAPPING_COLUMNS:
        raise ValueError(f"{path}: header must be {';'.join(MAPPING_COLUMNS)}")
    entries: dict[str, MappingEntry] = {}
    types: dict[str, TechnologyType] = {}
    for fields in rows[1:]:
        if len(fields) != len(MAPPING_COLUMNS):
            raise ValueError(
                f"{path}: row {fields!r} has {len(fields)} fields, "
                f"expected {len(MAPPING_COLUMNS)}"
            )
        technologie, technology, type_name, include_text, note = (
            field.strip() for field in fields
        )
        include = {"true": True, "false": False}.get(include_text.lower())
        if include is None:
            raise ValueError(
                f"{path}: include of {technologie!r} must be True or False, "
                f"got {include_text!r}"
            )
        technology_type = TechnologyType.from_string(type_name)
        if technologie in entries:
            raise ValueError(f"{path}: {technologie!r} is mapped twice")
        if types.setdefault(technology, technology_type) is not technology_type:
            raise ValueError(f"{path}: {technology!r} has two technology types")
        entries[technologie] = MappingEntry(
            technologie, technology, technology_type, include, note
        )
    return entries


@dataclass(frozen=True)
class _Row:
    """One raw row with a parameter the adapter reads."""

    order: float
    uid: str
    technologie: str
    label: str | None
    label_unit: str | None
    key: str
    year: int | None
    jahr: str | None
    wert: str | None
    einheit: str | None
    unsicherheit: str | None


class _TechnologyError(Exception):
    """Stops the conversion of one technology; becomes an error issue."""

    def __init__(self, parameter: str, uid: str, message: str) -> None:
        super().__init__(message)
        self.parameter = parameter
        self.uid = uid
        self.message = message


def _text(value: Any) -> str | None:
    """Return a cell as text, ``None`` for an empty cell or NaN."""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    return value if isinstance(value, str) else str(value)


def _year(text: str | None) -> int | None:
    """Parse a year given as ``"2026"`` or ``"2026.0"``; ``None`` otherwise."""
    if text is None:
        return None
    try:
        number = float(text.strip())
    except ValueError:
        return None
    return int(number) if number.is_integer() else None


def _order(text: str | None) -> float:
    """Sort key of a row id; ids that are not numbers sort last."""
    try:
        return float(text) if text is not None else math.inf
    except ValueError:
        return math.inf


def _object_frame(columns: dict[str, list[str | None]]) -> pd.DataFrame:
    """Frame of text columns with ``None`` for empty cells (object dtype)."""
    return pd.DataFrame(columns, columns=list(columns), dtype=object)


def _check_columns(raw: pd.DataFrame) -> None:
    """Raise ``ValueError`` naming the columns of :data:`RAW_COLUMNS` missing."""
    missing = [column for column in RAW_COLUMNS if column not in raw.columns]
    if missing:
        raise ValueError(f"raw rows lack the column(s) {', '.join(missing)}")


def _records(raw: pd.DataFrame) -> list[_Row]:
    """Rows of the adapter's parameters, sorted by id."""
    rows = []
    for values in zip(*(raw[column] for column in RAW_COLUMNS)):
        text = dict(zip(RAW_COLUMNS, (_text(value) for value in values)))
        key = normalize_parameter_name(text["parameter"])
        if key not in ADAPTER_PARAMETERS:
            continue
        rows.append(
            _Row(
                order=_order(text["id"]),
                uid=text["uid"] or "",
                technologie=(text["technologie"] or "").strip(),
                label=text["dimensionierung"],
                label_unit=text["dimensionierungseinheit"],
                key=key,
                year=_year(text["jahr"]),
                jahr=text["jahr"],
                wert=text["wert"],
                einheit=text["einheit"],
                unsicherheit=text["unsicherheit"],
            )
        )
    rows.sort(key=lambda row: row.order)
    return rows


def _number(row: _Row) -> float:
    """Parse the value of a row; ``nan`` if missing.

    :raises _TechnologyError: If the value is mangled or not a number.
    """
    try:
        return parse_german_number(row.wert)
    except MangledNumber as error:
        raise _TechnologyError(row.key, row.uid, str(error)) from None
    except ValueError:
        raise _TechnologyError(
            row.key, row.uid, f"value {row.wert!r} is not a number"
        ) from None


class _TechnologyConverter:
    """Conversion of the rows of one technology.

    :param technology: Technology name of the cost functions.
    :param technology_type: Technology category.
    :param rows: Rows of all catalog names mapped to the technology.
    :param issues: List the issues are appended to.
    """

    def __init__(
        self,
        technology: str,
        technology_type: TechnologyType,
        rows: list[_Row],
        issues: list[ConversionIssue],
    ) -> None:
        self.technology = technology
        self.technology_type = technology_type
        self.rows = rows
        self.issues = issues
        self.support = [row for row in rows if row.year == SUPPORT_YEAR]
        self.groups: dict[tuple[str, str | None], list[_Row]] = defaultdict(list)
        for row in self.support:
            self.groups[(row.technologie, row.label)].append(row)
        self.sizes: dict[tuple[str, str | None], float] = {}
        self.labels_without_size_row: list[str] = []
        self.unit_text = ""
        self.k = 1.0

    def issue(self, severity: Severity, parameter: str, uid: str, message: str) -> None:
        """Append an issue of this technology."""
        self.issues.append(
            ConversionIssue(self.technology, parameter, uid, message, severity)
        )

    def convert(self) -> list[CostFunction]:
        """Build the cost functions of all years.

        :return: Functions sorted by investment year.
        :raises _TechnologyError: If no function can be built.
        """
        investment_rows = [row for row in self.support if row.key == INVESTMENT_TOTAL]
        size_unit = self.size_unit(investment_rows)
        points = self.points(investment_rows)
        if len({size for size, _, _ in points}) < 2:
            raise _TechnologyError(
                INVESTMENT_TOTAL,
                "",
                f"fewer than 2 support points with distinct sizes in {SUPPORT_YEAR}",
            )
        size_min = min(size for size, _, _ in points)
        size_max = max(size for size, _, _ in points)
        forms = self.investment_forms(points)
        if self.labels_without_size_row:
            self.issue(
                "info",
                SIZE,
                "",
                "no size row for support point(s) "
                f"{', '.join(map(repr, self.labels_without_size_row))}: "
                "size taken from the label dimensionierung",
            )
        share = self.installation_share(size_min, size_max)
        fixed_om = self.fixed_om()
        lifetime_a = self.lifetime()
        uncertainty = self.uncertainty(investment_rows)
        if SUPPORT_YEAR in forms:
            self.validate(forms[SUPPORT_YEAR], points, size_unit)
        functions = []
        for year, form in sorted(forms.items()):
            try:
                functions.append(
                    CostFunction(
                        technology=self.technology,
                        source=KWW_SOURCE,
                        technology_type=self.technology_type,
                        size_unit=size_unit,
                        investment_year=year,
                        size_min=size_min,
                        size_max=size_max,
                        form=form,
                        cost_basis=CostBasis.ABSOLUTE,
                        fixed_om=fixed_om,
                        installation_included=True,
                        installation_share=share,
                        lifetime_a=lifetime_a,
                        tax_rate=0.0,
                        uncertainty_lower=-uncertainty,
                        uncertainty_upper=uncertainty,
                        currency="EUR",
                        price_year=KWW_PRICE_YEAR,
                    )
                )
            except (TypeError, ValueError) as error:
                raise _TechnologyError(
                    "", "", f"invalid cost function for {year}: {error}"
                ) from None
        return functions

    # ------------------------------------------------------------------
    # Sizes
    # ------------------------------------------------------------------

    def size_unit(self, investment_rows: list[_Row]) -> str:
        """Determine the size unit and factor ``k`` from the investment rows.

        :return: Normalised size unit.
        :raises _TechnologyError: Without investment rows, with more than one
            unit, or with a unit not in the unit table.
        """
        if not investment_rows:
            raise _TechnologyError(
                INVESTMENT_TOTAL,
                "",
                f"fewer than 2 support points: no Investitionskosten gesamt "
                f"for {SUPPORT_YEAR}",
            )
        units = sorted({row.label_unit or "" for row in investment_rows})
        if len(units) > 1:
            raise _TechnologyError(
                INVESTMENT_TOTAL,
                "",
                f"support points in more than one size unit: {units!r}",
            )
        self.unit_text = units[0]
        try:
            size_unit, self.k = normalize_size_unit(self.unit_text)
        except UnknownUnit as error:
            raise _TechnologyError(SIZE, "", str(error)) from None
        return size_unit

    def size_of(self, row: _Row) -> float:
        """Size of the support point of ``row`` in the normalised unit.

        :raises _TechnologyError: If the group has more than one size row,
            or its size is not a positive number.
        """
        group = (row.technologie, row.label)
        if group in self.sizes:
            return self.sizes[group]
        size_rows = [
            other
            for other in self.groups[group]
            if other.key == SIZE and other.einheit == self.unit_text
        ]
        if len(size_rows) > 1:
            raise _TechnologyError(
                SIZE,
                size_rows[1].uid,
                f"more than one size row in {self.unit_text!r} for support point "
                f"{row.label!r}",
            )
        if size_rows:
            uid = size_rows[0].uid
            value = _number(size_rows[0])
        else:
            uid = ""
            self.labels_without_size_row.append(str(row.label))
            value = _number(dataclasses.replace(row, uid="", key=SIZE, wert=row.label))
        if not (math.isfinite(value) and value > 0):
            raise _TechnologyError(
                SIZE,
                uid,
                f"size of support point {row.label!r} is not a positive number",
            )
        self.sizes[group] = value * self.k
        return self.sizes[group]

    def points(self, rows: Iterable[_Row]) -> list[tuple[float, float, str]]:
        """Support points ``(size, value, uid)`` of rows; missing values dropped."""
        points = []
        for row in rows:
            value = _number(row)
            if math.isnan(value):
                self.issue(
                    "info",
                    row.key,
                    row.uid,
                    f"support point {row.label!r} has no value: skipped",
                )
                continue
            points.append((self.size_of(row), value, row.uid))
        return points

    # ------------------------------------------------------------------
    # Investment cost
    # ------------------------------------------------------------------

    def investment_forms(
        self, points: Sequence[tuple[float, float, str]]
    ) -> dict[int, CostForm]:
        """Investment cost form per year.

        :param points: Support points ``(size, total cost in EUR, uid)``.
        :return: Form by investment year.
        :raises _TechnologyError: For a mangled or non-numeric ``a``/``b``,
            a row without a year, two rows of one parameter and year, or a
            failed fit.
        """
        parameters: dict[int, dict[str, _Row]] = defaultdict(dict)
        for row in self.rows:
            if row.key not in (PARAMETER_A, PARAMETER_B):
                continue
            if row.year is None:
                raise _TechnologyError(
                    row.key, row.uid, f"year {row.jahr!r} is not a year"
                )
            if row.key in parameters[row.year]:
                raise _TechnologyError(
                    row.key, row.uid, f"more than one {row.key} for {row.year}"
                )
            parameters[row.year][row.key] = row
        values = {
            year: {key: _number(row) for key, row in found.items()}
            for year, found in parameters.items()
        }
        forms: dict[int, CostForm] = {}
        for year in sorted(values):
            a = values[year].get(PARAMETER_A, math.nan)
            b = values[year].get(PARAMETER_B, math.nan)
            if math.isnan(a) or math.isnan(b):
                self.issue(
                    "warning",
                    PARAMETER_A if math.isnan(a) else PARAMETER_B,
                    "",
                    f"cost curve parameter missing for {year}: no function",
                )
                continue
            forms[year] = PowerLaw(0.0, a, b)
        if forms:
            return forms
        try:
            fitted = fit_cost_form(
                [size for size, _, _ in points],
                [total for _, total, _ in points],
                "power_law",
                fixed=_THROUGH_ORIGIN,
            ).form
        except (ValueError, RuntimeError) as error:
            raise _TechnologyError(
                INVESTMENT_TOTAL,
                "",
                f"no cost curve parameters and the fit failed: {error}",
            ) from None
        self.issue(
            "info",
            INVESTMENT_TOTAL,
            "",
            f"no cost curve parameters: fitted from {len(points)} support points "
            f"for {SUPPORT_YEAR}",
        )
        return {SUPPORT_YEAR: fitted}

    def validate(
        self,
        form: CostForm,
        points: Sequence[tuple[float, float, str]],
        size_unit: str,
    ) -> None:
        """Warn about support points that deviate from the 2026 function."""
        for size, total, uid in points:
            predicted = np.asarray(form.evaluate(size), dtype=float).item()
            deviation = abs(predicted - total) / abs(total) if total else math.inf
            if deviation > VALIDATION_REL_TOL:
                self.issue(
                    "warning",
                    INVESTMENT_TOTAL,
                    uid,
                    f"support point at {size:g} {size_unit}: function gives "
                    f"{predicted:.6g} EUR, catalog {total:.6g} EUR "
                    f"({deviation:.1%} deviation)",
                )

    # ------------------------------------------------------------------
    # Values copied to all years
    # ------------------------------------------------------------------

    def _support_rows(self, key: str) -> list[_Row]:
        return [row for row in self.support if row.key == key]

    def _distinct_points(
        self, parameter: str, points: Sequence[tuple[float, float, str]]
    ) -> list[tuple[float, float]] | None:
        """Support points sorted by size, one per size.

        Points of equal size and equal value (rel. :data:`_EQUAL_REL_TOL`)
        are merged.

        :return: ``(size, value)`` pairs; ``None`` with a warning issue if
            two points of equal size have different values.
        """
        merged: dict[float, tuple[float, str]] = {}
        for size, value, uid in points:
            if size not in merged:
                merged[size] = (value, uid)
            elif not math.isclose(value, merged[size][0], rel_tol=_EQUAL_REL_TOL):
                self.issue(
                    "warning",
                    parameter,
                    uid,
                    f"two support points of size {size:g} with different values: "
                    "not used",
                )
                return None
        return sorted((size, value) for size, (value, _) in merged.items())

    def installation_share(self, size_min: float, size_max: float) -> CostForm | None:
        """Share of installation in the total investment (dimensionless).

        Equal shares at all support points (or a single one) give a
        :class:`Constant`; otherwise a :class:`PiecewiseLinear` form through
        the support points. The form is used only if its values at the
        support points and at the limits of the size range are in ``[0, 1)``.

        :param size_min: Lower limit of the size range, normalised unit.
        :param size_max: Upper limit of the size range, normalised unit.
        :return: Share form; ``None`` without usable values.
        """
        rows = self._support_rows(INSTALLATION_SHARE)
        units = sorted({(row.einheit or "").strip() for row in rows})
        if any(unit != SHARE_UNIT for unit in units):
            self.issue(
                "info",
                INSTALLATION_SHARE,
                "",
                f"installation share in {units!r}, expected {SHARE_UNIT!r}: "
                "share not used",
            )
            return None
        points = self.points(rows)
        if not points:
            self.issue(
                "info", INSTALLATION_SHARE, "", "no installation share: not used"
            )
            return None
        shares = [(size, value / 100.0, uid) for size, value, uid in points]
        candidate: CostForm
        if all(
            math.isclose(share, shares[0][1], rel_tol=_EQUAL_REL_TOL)
            for _, share, _ in shares
        ):
            candidate = Constant(shares[0][1])
        else:
            distinct = self._distinct_points(INSTALLATION_SHARE, shares)
            if distinct is None:
                return None
            candidate = PiecewiseLinear.from_points(*zip(*distinct))
        check = [share for _, share, _ in shares] + [
            np.asarray(candidate.evaluate(size), dtype=float).item()
            for size in (size_min, size_max)
        ]
        if not all(0.0 <= share < 1.0 for share in check):
            self.issue(
                "warning",
                INSTALLATION_SHARE,
                "",
                "installation share outside [0, 1): not used",
            )
            return None
        return candidate

    def fixed_om(self) -> CostForm | None:
        """Annual fixed O&M cost in EUR/a over the size (absolute basis).

        :return: :class:`PiecewiseLinear` form through the support points;
            ``None`` with fewer than 2 distinct sizes, another unit, or two
            points of equal size and different value.
        """
        rows = self._support_rows(FIXED_OM)
        units = sorted({(row.einheit or "").strip() for row in rows})
        if any(unit not in OM_UNITS for unit in units):
            self.issue(
                "info",
                FIXED_OM,
                "",
                f"fixed O&M in {units!r}, expected one of {sorted(OM_UNITS)!r}: "
                "not used",
            )
            return None
        distinct = self._distinct_points(FIXED_OM, self.points(rows))
        if distinct is None:
            return None
        if len(distinct) < 2:
            self.issue(
                "info",
                FIXED_OM,
                "",
                f"fixed O&M: {len(distinct)} support point(s) with distinct sizes, "
                "at least 2 needed: not used",
            )
            return None
        return PiecewiseLinear.from_points(*zip(*distinct))

    def lifetime(self) -> float | None:
        """Lifetime in a: first value of the support points."""
        values = [
            (value, row.uid)
            for row in self._support_rows(LIFETIME)
            if not math.isnan(value := _number(row))
        ]
        if not values:
            self.issue("info", LIFETIME, "", "no lifetime given")
            return None
        self._warn_if_not_constant(LIFETIME, "lifetime", values)
        return values[0][0]

    def uncertainty(self, investment_rows: list[_Row]) -> float:
        """Relative uncertainty ``u`` of the investment cost (dimensionless).

        :return: First value of ``unsicherheit`` of the investment rows,
            0.0 if none is given.
        """
        values = []
        for row in investment_rows:
            if row.unsicherheit is None or not row.unsicherheit.strip():
                continue
            try:
                value = parse_german_number(row.unsicherheit)
            except ValueError:
                self.issue(
                    "warning",
                    INVESTMENT_TOTAL,
                    row.uid,
                    f"uncertainty {row.unsicherheit!r} is not a number: ignored",
                )
                continue
            if not math.isnan(value):
                values.append((value, row.uid))
        if not values:
            return 0.0
        self._warn_if_not_constant(INVESTMENT_TOTAL, "uncertainty", values)
        u = values[0][0]
        if u < 0:
            self.issue(
                "warning",
                INVESTMENT_TOTAL,
                values[0][1],
                f"negative uncertainty {u:g}: its magnitude is used",
            )
        return abs(u)

    def _warn_if_not_constant(
        self, parameter: str, what: str, values: list[tuple[float, str]]
    ) -> None:
        first = values[0][0]
        for value, uid in values[1:]:
            if not math.isclose(value, first, rel_tol=_EQUAL_REL_TOL):
                self.issue(
                    "warning",
                    parameter,
                    uid,
                    f"{what} differs between support points ({value:g} vs "
                    f"{first:g}): first value used",
                )
                return


class KWWTechnikkatalogAdapter:
    """Adapter for the KWW-Technikkatalog Wärmeplanung.

    :param client: OEP client; a default :class:`OEPClient` is created when
        the OEP is first read.
    :param snapshot_path: Snapshot file; default
        :data:`DEFAULT_SNAPSHOT_PATH`.
    :param mapping_path: Mapping file; default :data:`DEFAULT_MAPPING_PATH`.
    """

    name = "kww_technikkatalog"
    """Short name of the catalog."""
    table = KWW_TABLE
    """Name of the table on the OEP."""
    attribution: Mapping[str, str] = KWW_ATTRIBUTION
    """Title, license, attribution text and address of the catalog."""

    def __init__(
        self,
        client: OEPClient | None = None,
        snapshot_path: Path | None = None,
        mapping_path: Path | None = None,
    ) -> None:
        self.client = client
        self.snapshot_path = (
            Path(snapshot_path) if snapshot_path is not None else DEFAULT_SNAPSHOT_PATH
        )
        self.mapping_path = (
            Path(mapping_path) if mapping_path is not None else DEFAULT_MAPPING_PATH
        )
        self._mapping: dict[str, MappingEntry] | None = None

    @property
    def mapping(self) -> dict[str, MappingEntry]:
        """Entries of the mapping file by catalog name (read once)."""
        if self._mapping is None:
            self._mapping = read_mapping(self.mapping_path)
        return self._mapping

    # ------------------------------------------------------------------
    # Reading
    # ------------------------------------------------------------------

    def fetch(self, source: SourceMode = "auto") -> pd.DataFrame:
        """Read the raw rows of the table.

        :param source: ``"oep"`` (OEP only), ``"snapshot"`` (snapshot only)
            or ``"auto"`` (OEP; the snapshot with one logged warning if the
            OEP is unavailable).
        :return: Raw rows, all values as text or ``None`` (object dtype).
        :raises ValueError: For another ``source``.
        :raises OEPUnavailable: With ``"oep"`` if the OEP cannot be read.
        :raises FileNotFoundError: If the snapshot is needed but missing.
        """
        if source not in get_args(SourceMode):
            raise ValueError(
                f"source must be one of {get_args(SourceMode)}, got {source!r}"
            )
        if source == "snapshot":
            return self.read_snapshot()
        if self.client is None:
            self.client = OEPClient()
        if source == "oep":
            return _rows_frame(self.client.rows(self.table))
        try:
            return _rows_frame(self.client.rows(self.table))
        except OEPUnavailable as error:
            logger.warning(
                "OEP unavailable (%s); using the snapshot %s", error, self.snapshot_path
            )
            return self.read_snapshot()

    def read_snapshot(self) -> pd.DataFrame:
        """Read the snapshot file.

        Format: ``;``-separated, UTF-8 with BOM, all values text; an empty
        cell becomes ``None``.

        :return: Raw rows as text (object dtype).
        :raises FileNotFoundError: If the snapshot file does not exist.
        """
        return read_snapshot_file(self.snapshot_path)

    def select_rows(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Rows the adapter reads: mapped, included, adapter parameters.

        :param raw: Raw rows as from :meth:`fetch`.
        :return: The selected rows with all columns, values unchanged.
        :raises ValueError: If a column of :data:`RAW_COLUMNS` is missing.
        """
        _check_columns(raw)
        included = {name for name, entry in self.mapping.items() if entry.include}
        keep = [
            (_text(technologie) or "").strip() in included
            and normalize_parameter_name(_text(parameter)) in ADAPTER_PARAMETERS
            for technologie, parameter in zip(raw["technologie"], raw["parameter"])
        ]
        return raw.loc[keep].reset_index(drop=True)

    # ------------------------------------------------------------------
    # Conversion
    # ------------------------------------------------------------------

    def to_cost_functions(self, raw: pd.DataFrame) -> ConversionResult:
        """Convert raw rows into cost functions.

        :param raw: Raw rows with the columns of :data:`RAW_COLUMNS`.
        :return: Functions sorted by ``(technology, investment_year)`` and
            the issues found.
        :raises ValueError: If a column of :data:`RAW_COLUMNS` is missing.
        """
        _check_columns(raw)
        rows = _records(raw)
        mapping = self.mapping
        issues: list[ConversionIssue] = []
        unmapped = sorted(
            {
                row.technologie
                for row in rows
                if row.key == PARAMETER_A and row.technologie not in mapping
            }
        )
        for technologie in unmapped:
            issues.append(
                ConversionIssue(
                    technologie,
                    PARAMETER_A,
                    "",
                    f"technology {technologie!r} is not in the mapping file: skipped",
                    "warning",
                )
            )
        by_technology: dict[str, list[_Row]] = defaultdict(list)
        types: dict[str, TechnologyType] = {}
        for row in rows:
            entry = mapping.get(row.technologie)
            if entry is None or not entry.include:
                continue
            by_technology[entry.technology].append(row)
            types[entry.technology] = entry.technology_type
        functions: list[CostFunction] = []
        for technology in sorted(by_technology):
            converter = _TechnologyConverter(
                technology, types[technology], by_technology[technology], issues
            )
            try:
                functions.extend(converter.convert())
            except _TechnologyError as error:
                converter.issue("error", error.parameter, error.uid, error.message)
        functions.sort(
            key=lambda function: (function.technology, function.investment_year)
        )
        return ConversionResult(functions, issues)


def read_snapshot_file(path: Path) -> pd.DataFrame:
    """Read a snapshot file of the catalog table.

    Format: ``;``-separated, UTF-8 with BOM, all values text; an empty cell
    becomes ``None``.

    :param path: Path of the snapshot file.
    :return: Raw rows as text (object dtype).
    :raises FileNotFoundError: If the file does not exist; the message names
        the script that writes it.
    """
    if not path.is_file():
        raise FileNotFoundError(
            f"snapshot of {KWW_TABLE!r} not found: {path}; "
            f"write it with {UPDATE_SCRIPT}"
        )
    frame = pd.read_csv(
        path, sep=";", dtype=str, keep_default_na=False, encoding="utf-8-sig"
    )
    return _object_frame(
        {
            column: [_text(value) or None for value in frame[column]]
            for column in frame.columns
        }
    )


def _rows_frame(rows: Iterable[dict[str, Any]]) -> pd.DataFrame:
    """Frame of OEP rows with all values as text or ``None``.

    :param rows: Rows as returned by :meth:`OEPClient.rows`.
    :return: One column per key (in order of first appearance, at least
        :data:`RAW_COLUMNS`), object dtype.
    """
    records = list(rows)
    columns: dict[str, None] = {}
    for record in records:
        columns.update(dict.fromkeys(record))
    names = list(columns) or list(RAW_COLUMNS)
    return _object_frame(
        {name: [_text(record.get(name)) for record in records] for name in names}
    )
