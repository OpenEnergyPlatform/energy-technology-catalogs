"""Excel workbook of cost functions with live formulas.

:func:`export_workbook` writes one workbook in which every cost value is a
cell formula that repeats the calculation of
:meth:`CostFunction.calculate_cost`: clamp the size to the valid range (unless
``extrapolate``), evaluate the form, remove or add planning and installation,
apply the uncertainty band, remove value-added tax (unless ``include_tax``),
convert between specific and absolute cost, and multiply by the price factor
from ``price_year`` to ``target_year``. Changing a cell of ``Inputs`` or an
editable column of ``Parameters`` recalculates all results.

Sheets: ``README``, ``Inputs``, ``Parameters``, ``Tables`` (support points of
piecewise linear forms), ``PriceIndex``, ``Evaluation`` (long table, one block
of ``sizes_per_function + 1`` rows per function), ``ChartData`` and ``Chart``.

Bands that have no closed form in the workbook (random parameters, lognormal
output uncertainty, absolute or direct output mode) are written as numbers
computed at export and listed in ``README``.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import io
import logging
import math
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from openpyxl import Workbook
from openpyxl.chart import Reference, ScatterChart, Series
from openpyxl.chart.series import SeriesLabel, StrRef
from openpyxl.utils import get_column_letter
from openpyxl.workbook.defined_name import DefinedName
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.worksheet.worksheet import Worksheet

from energy_technology_catalogs.costs.core import (
    CostBasis,
    CostFunction,
    currency_label,
)
from energy_technology_catalogs.costs.export.formulas import (
    FORM_FORMULAS,
    form_formula,
    quantile_formula,
)
from energy_technology_catalogs.costs.forms import CostForm, PiecewiseLinear
from energy_technology_catalogs.costs.inflation import PriceIndex
from energy_technology_catalogs.costs.uncertainty import (
    Distribution,
    DistributionKind,
    OutputUncertaintyMode,
    UncertainCostFunction,
    distribution_from_bounds,
)


logger = logging.getLogger(__name__)

MONEY_FORMAT = "#,##0.00"
STATIC_SAMPLES = 1000
"""Monte Carlo samples per size for static bands of random parameters."""

_PREFIX = (
    "id",
    "name",
    "origin",
    "technology",
    "source",
    "investment_year",
    "technology_type",
    "size_unit",
    "size_min",
    "size_max",
    "size_from",
    "size_to",
    "probe_size",
    "cost_basis",
    "tax_rate",
    "price_year",
    "installation_included",
)
_EVALUATION = (
    "id",
    "name",
    "row_kind",
    "size",
    "size_used",
    "base",
    "share",
    "price_factor",
    "cost_specific",
    "cost_absolute",
    "low_specific",
    "high_specific",
    "low_absolute",
    "high_absolute",
    "fixed_om_specific",
    "fixed_om_absolute",
)
_E = {name: get_column_letter(i + 1) for i, name in enumerate(_EVALUATION)}
_INPUTS = (
    ("target_year", "Price year of the results; empty: no price adjustment."),
    ("include_installation", "TRUE: include planning and installation."),
    ("include_tax", "TRUE: include value-added tax."),
    ("extrapolate", "TRUE: evaluate forms outside [size_min, size_max]."),
    ("q_low", "Probability level of the lower band, in (0, 1)."),
    ("q_high", "Probability level of the upper band, in (0, 1)."),
)
_DISTRIBUTION_VALUES: dict[DistributionKind, tuple[str, ...]] = {
    DistributionKind.UNIFORM: ("lower", "upper"),
    DistributionKind.TRIANGULAR: ("lower", "mode", "upper"),
    DistributionKind.NORMAL: ("mean", "std_dev"),
    DistributionKind.LAPLACE: ("mean", "scale"),
    DistributionKind.DETERMINISTIC: ("mean",),
}
_ROLES = (("form", "p"), ("fixed_om", "om_p"), ("installation_share", "share_p"))


@dataclass
class _Band:
    """Uncertainty band of one function.

    :param live: True for a band written as formulas, False for numbers.
    :param distribution: Distribution of the relative deviation (live only).
    :param shift: Mean subtracted in the mean-preserving mode, else 0.
    :param uncertain: Function used for static bands.
    :param reason: Why a band is static.
    """

    live: bool
    distribution: Distribution | None = None
    shift: float = 0.0
    uncertain: UncertainCostFunction | None = None
    reason: str = ""


def _band(
    function: CostFunction, distribution: str, mode: OutputUncertaintyMode
) -> _Band | None:
    """Decide how the band of ``function`` is written; None without a band."""
    if isinstance(function, UncertainCostFunction):
        uncertain: UncertainCostFunction | None = function
        output = function.output_uncertainty
        mode = function.output_mode
        if function.parameter_uncertainty:
            return _Band(False, uncertain=function, reason="random parameters")
        if output is None:
            return None
    else:
        output = distribution_from_bounds(
            function.uncertainty_lower, function.uncertainty_upper, distribution
        )
        if output is None:
            return None
        uncertain = UncertainCostFunction.from_bounds(function, distribution, mode)
    if output.kind is DistributionKind.LOGNORMAL:
        return _Band(False, uncertain=uncertain, reason="lognormal output uncertainty")
    if mode in (OutputUncertaintyMode.ABSOLUTE, OutputUncertaintyMode.DIRECT):
        return _Band(False, uncertain=uncertain, reason=f"{mode.value} output mode")
    shift = (
        output.mean_value
        if mode is OutputUncertaintyMode.RELATIVE_MEAN_PRESERVING
        else 0.0
    )
    return _Band(True, distribution=output, shift=shift)


def _size_window(function: CostFunction) -> tuple[float, float, float]:
    """Default ``size_from``, ``size_to`` and ``probe_size``.

    A ``size_min`` of 0 cannot start a logarithmic grid; the grid then starts
    at ``size_max / 1000``.
    """
    start = function.size_min if function.size_min > 0 else function.size_max / 1e3
    return start, function.size_max, math.sqrt(start * function.size_max)


def _grid(start: float, end: float, n: int) -> list[float]:
    """Logarithmic grid as the ``size`` formula of ``Evaluation`` computes it."""
    return [
        math.exp(math.log(start) + i / (n - 1) * (math.log(end) - math.log(start)))
        for i in range(n)
    ]


def _index_years(
    price_index: PriceIndex, functions: Sequence[CostFunction]
) -> tuple[list[int], tuple[int, int] | None]:
    """Years of the ``PriceIndex`` sheet and the valid target year range.

    The factor from year ``a`` to ``b`` needs the rates of ``a + 1 ... b``,
    so the valid range starts one year before the first rate. Price years of
    functions outside it are added with a rate of 0, as
    :meth:`PriceIndex.factor` counts them.
    """
    years = set(price_index.rates)
    valid = (min(years) - 1, max(years)) if years else None
    known = set(years) | {f.price_year for f in functions if f.price_year is not None}
    if valid:
        known |= set(valid)
    return list(range(min(known), max(known) + 1)), valid


def _add_name(book: Workbook, name: str, reference: str) -> None:
    book.defined_names[name] = DefinedName(name, attr_text=reference)


def _write_rows(sheet: Worksheet, rows: Iterable[Sequence[Any]]) -> None:
    for row in rows:
        sheet.append(list(row))


def _parameter_columns(functions: Sequence[CostFunction]) -> list[str]:
    """Header of the ``Parameters`` sheet."""

    def width(forms: Iterable[CostForm | None]) -> int:
        return max([len(f.parameters()) for f in forms if f is not None] + [1])

    columns = [*_PREFIX, "form_kind"]
    columns += [f"p{i}" for i in range(1, width(f.form for f in functions) + 1)]
    columns.append("om_kind")
    columns += [f"om_p{i}" for i in range(1, width(f.fixed_om for f in functions) + 1)]
    columns.append("share_kind")
    columns += [
        f"share_p{i}"
        for i in range(1, width(f.installation_share for f in functions) + 1)
    ]
    return columns + ["dist", "d1", "d2", "d3", "shift"]


class _Builder:
    """Writes the sheets of one workbook; holds the cell layout."""

    def __init__(
        self,
        functions: Sequence[CostFunction],
        *,
        sizes_per_function: int,
        target_year: int | None,
        price_index: PriceIndex,
        quantiles: tuple[float, float],
        distribution: str,
        output_mode: OutputUncertaintyMode,
        include_installation: bool,
        include_tax: bool,
        chart_slots: int,
        attribution: Mapping[str, str] | None,
        origins: Sequence[str] | None = None,
    ) -> None:
        self.functions = functions
        self.origins = list(origins) if origins is not None else None
        # the names fill the chart slot lists and must be unique: functions
        # of different origins can share their name
        several = self.origins is not None and len(set(self.origins)) > 1
        self.names = [
            f"{f.name} [{self.origins[i]}]" if several and self.origins else f.name
            for i, f in enumerate(functions)
        ]
        self.n = sizes_per_function
        self.target_year = target_year
        self.index = price_index
        self.quantiles = quantiles
        self.include_installation = include_installation
        self.include_tax = include_tax
        self.chart_slots = chart_slots
        self.attribution = attribution
        self.bands = [_band(f, distribution, output_mode) for f in functions]
        self.columns = _parameter_columns(functions)
        self.col = {
            name: get_column_letter(i + 1) for i, name in enumerate(self.columns)
        }
        self.years, self.valid_years = _index_years(price_index, functions)
        self.tables: dict[tuple[int, str], tuple[str, str]] = {}
        self.chart_series: list[Series] = []
        self.book = Workbook()

    # -- helpers --------------------------------------------------------

    def par(self, name: str, number: int) -> str:
        """Absolute reference of a ``Parameters`` cell of function ``number``."""
        return f"Parameters!${self.col[name]}${number + 1}"

    def factor(self, function: CostFunction) -> float:
        """Price factor from the price year of ``function`` to ``target_year``."""
        if self.target_year is None or function.price_year is None:
            return 1.0
        return self.index.factor(function.price_year, self.target_year)

    # -- sheets ---------------------------------------------------------

    def build(self) -> Workbook:
        readme = self.book.active
        assert readme is not None
        readme.title = "README"
        for title in ("Inputs", "Parameters", "Tables", "PriceIndex"):
            self.book.create_sheet(title)
        self.write_inputs()
        self.write_parameters()
        self.write_tables()
        self.write_price_index()
        self.write_evaluation()
        self.write_chart()
        self.write_readme(readme)
        return self.book

    def write_inputs(self) -> None:
        sheet = self.book["Inputs"]
        sheet.append(["input", "value", "description"])
        values: dict[str, Any] = {
            "target_year": self.target_year,
            "include_installation": self.include_installation,
            "include_tax": self.include_tax,
            "extrapolate": False,
            "q_low": self.quantiles[0],
            "q_high": self.quantiles[1],
        }
        for row, (name, text) in enumerate(_INPUTS, start=2):
            sheet.append([name, values[name], text])
            _add_name(self.book, name, f"Inputs!$B${row}")
        years = DataValidation(type="list", formula1="pi_year", allow_blank=True)
        sheet.add_data_validation(years)
        years.add("B2")
        slots = DataValidation(type="list", formula1="function_names", allow_blank=True)
        sheet.add_data_validation(slots)
        first = len(_INPUTS) + 2
        for k in range(1, self.chart_slots + 1):
            row = first + k - 1
            default = self.names[k - 1] if k <= len(self.functions) else None
            sheet.append(
                [f"chart_function_{k}", default, f"Function shown in chart slot {k}."]
            )
            _add_name(self.book, f"chart_function_{k}", f"Inputs!$B${row}")
            slots.add(f"B{row}")
        sheet.column_dimensions["A"].width = 22
        sheet.column_dimensions["B"].width = 48

    def write_parameters(self) -> None:
        sheet = self.book["Parameters"]
        sheet.append(self.columns)
        for number, (function, band) in enumerate(
            zip(self.functions, self.bands), start=1
        ):
            size_from, size_to, probe = _size_window(function)
            values: dict[str, Any] = {
                "id": number,
                "name": self.names[number - 1],
                "origin": None if self.origins is None else self.origins[number - 1],
                "technology": function.technology,
                "source": function.source,
                "investment_year": function.investment_year,
                "technology_type": function.technology_type.value,
                "size_unit": function.size_unit,
                "size_min": function.size_min,
                "size_max": function.size_max,
                "size_from": size_from,
                "size_to": size_to,
                "probe_size": probe,
                "cost_basis": function.cost_basis.value,
                "tax_rate": function.tax_rate,
                "price_year": function.price_year,
                "installation_included": function.installation_included,
                "form_kind": function.form.kind,
            }
            for role, prefix in _ROLES:
                form = getattr(function, role)
                if role != "form":
                    values[f"{prefix[:-2]}_kind"] = None if form is None else form.kind
                if form is not None:
                    for i, value in enumerate(form.parameters().values(), start=1):
                        values[f"{prefix}{i}"] = value
            if band is not None and band.live:
                assert band.distribution is not None
                values["dist"] = band.distribution.kind.value
                names = _DISTRIBUTION_VALUES[band.distribution.kind]
                for i, name in enumerate(names, start=1):
                    values[f"d{i}"] = getattr(band.distribution, name)
                values["shift"] = band.shift
            elif band is not None:
                values["dist"] = "static"
            sheet.append([values.get(name) for name in self.columns])
        _add_name(
            self.book,
            "function_names",
            f"Parameters!${self.col['name']}$2:${self.col['name']}"
            f"${len(self.functions) + 1}",
        )
        sheet.freeze_panes = "C2"

    def write_tables(self) -> None:
        sheet = self.book["Tables"]
        tables = [
            (number, role, prefix, form)
            for number, function in enumerate(self.functions, start=1)
            for role, prefix in _ROLES
            if isinstance(form := getattr(function, role), PiecewiseLinear)
        ]
        width = max([len(t[3].sizes) for t in tables] + [1])
        sheet.append(
            ["id", "role", "row"] + [f"point_{i}" for i in range(1, width + 1)]
        )
        for number, role, prefix, form in tables:
            row = sheet.max_row + 1
            values = [
                f"={self.par(f'{prefix}{i}', number)}"
                for i in range(1, len(form.sizes) + 1)
            ]
            sheet.append([number, role, "sizes", *form.sizes])
            sheet.append([number, role, "values", *values])
            last = get_column_letter(3 + len(form.sizes))
            self.tables[(number, role)] = (
                f"Tables!$D${row}:${last}${row}",
                f"Tables!$D${row + 1}:${last}${row + 1}",
            )

    def write_price_index(self) -> None:
        sheet = self.book["PriceIndex"]
        sheet.append(["year", "rate", "index"])
        for row, year in enumerate(self.years, start=2):
            rate = self.index.rates.get(year)
            if row == 2:
                sheet.append([year, rate, 1.0])
            else:
                sheet.append(
                    [year, 0.0 if rate is None else rate, f"=C{row - 1}*(1+B{row})"]
                )
        last = len(self.years) + 1
        _add_name(self.book, "pi_year", f"PriceIndex!$A$2:$A${last}")
        _add_name(self.book, "pi_rate", f"PriceIndex!$B$2:$B${last}")
        _add_name(self.book, "pi_index", f"PriceIndex!$C$2:$C${last}")

    def form_expression(
        self, function: CostFunction, number: int, role: str, size: str
    ) -> str:
        form: CostForm = getattr(function, role)
        prefix = dict(_ROLES)[role]
        params = [
            self.par(f"{prefix}{i}", number)
            for i in range(1, len(form.parameters()) + 1)
        ]
        return form_formula(form.kind, size, params, self.tables.get((number, role)))

    def write_evaluation(self) -> None:
        sheet = self.book.create_sheet("Evaluation")
        sheet.append(list(_EVALUATION))
        row = 2
        for number, (function, band) in enumerate(
            zip(self.functions, self.bands), start=1
        ):
            static = self.static_band(function, band)
            for j in range(self.n + 1):
                cells = self.evaluation_row(function, number, band, row, j)
                if static is not None:
                    cells[10:14] = static[j]
                sheet.append(cells)
                for column in range(6, len(_EVALUATION) + 1):
                    sheet.cell(row=row, column=column).number_format = MONEY_FORMAT
                row += 1
        sheet.freeze_panes = "D2"

    def evaluation_row(
        self,
        function: CostFunction,
        number: int,
        band: _Band | None,
        row: int,
        j: int,
    ) -> list[Any]:
        """Cells of one ``Evaluation`` row; ``j == n`` is the probe row."""
        p = lambda name: self.par(name, number)  # noqa: E731
        c = {name: f"{letter}{row}" for name, letter in _E.items()}
        if j < self.n:
            start, end = p("size_from"), p("size_to")
            size = (
                f"=IF(OR({start}<=0,{start}>{end}),NA(),"
                f"EXP(LN({start})+{j}/{self.n - 1}*(LN({end})-LN({start}))))"
            )
        else:
            size = f"=IF({p('probe_size')}<=0,NA(),{p('probe_size')})"
        used = (
            f"=IF(extrapolate,{c['size']},"
            f"MAX({p('size_min')},MIN({p('size_max')},{c['size']})))"
        )
        base = "=" + self.form_expression(function, number, "form", c["size_used"])
        share: Any = (
            0.0
            if function.installation_share is None
            else "="
            + self.form_expression(
                function, number, "installation_share", c["size_used"]
            )
        )
        factor = (
            "=IF(ISBLANK(target_year),1,INDEX(pi_index,MATCH(target_year,pi_year,0))"
            f"/INDEX(pi_index,MATCH({p('price_year')},pi_year,0)))"
        )
        per_size = (
            f'IF({p("cost_basis")}="{CostBasis.ABSOLUTE.value}",{c["size_used"]},1)'
        )
        b, s = c["base"], c["share"]
        specific = (
            f"=IF(include_installation={p('installation_included')},{b},"
            f"IF(include_installation,{b}/(1-{s}),{b}*(1-{s})))"
            f"/IF(include_tax,1,1+{p('tax_rate')})/{per_size}*{c['price_factor']}"
        )
        cells: list[Any] = [
            number,
            self.names[number - 1],
            "grid" if j < self.n else "probe",
            size,
            used,
            base,
            share,
            factor,
            specific,
            f"={c['cost_specific']}*{c['size']}",
            None,
            None,
            None,
            None,
            None,
            None,
        ]
        if band is not None and band.live:
            assert band.distribution is not None
            d = [p(f"d{i}") for i in range(1, 4)]
            for k, (q, side) in enumerate((("q_low", "low"), ("q_high", "high"))):
                quantile = quantile_formula(band.distribution.kind, q, d)
                cells[10 + k] = (
                    f"=IF(OR({q}<=0,{q}>=1),NA(),"
                    f"{c['cost_specific']}*(1+({quantile})-{p('shift')}))"
                )
                cells[12 + k] = f"={c[f'{side}_specific']}*{c['size']}"
        if function.fixed_om is not None:
            om = self.form_expression(function, number, "fixed_om", c["size_used"])
            cells[14] = f"=({om})/{per_size}*{c['price_factor']}"
            cells[15] = f"={c['fixed_om_specific']}*{c['size']}"
        return cells

    def static_band(
        self, function: CostFunction, band: _Band | None
    ) -> list[list[float]] | None:
        """Band values at the default sizes, or None for a live or no band.

        :return: Per row ``[low_specific, high_specific, low_absolute,
            high_absolute]`` at the settings of the export, in currency per
            size unit and currency.
        """
        if band is None or band.live:
            return None
        uncertain = band.uncertain
        assert uncertain is not None
        start, end, probe = _size_window(function)
        flags = {
            "include_installation": self.include_installation,
            "include_tax": self.include_tax,
        }
        factor = self.factor(function)
        rows = []
        for size in [*_grid(start, end, self.n), probe]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                if uncertain.supports_analytical_quantiles:
                    values = list(
                        uncertain.cost_quantiles(size, self.quantiles, **flags).values()
                    )
                else:
                    samples = uncertain.sample_cost(
                        size, STATIC_SAMPLES, rng=0, **flags
                    )
                    values = list(np.quantile(samples, self.quantiles))
            low, high = (float(v) * factor for v in values)
            rows.append([low, high, low * size, high * size])
        return rows

    def write_chart(self) -> None:
        data = self.book.create_sheet("ChartData")
        names = self.book.create_sheet("Chart")
        offset = self.n + 1
        last = len(self.functions) * offset + 1
        for k in range(1, self.chart_slots + 1):
            first = 4 * (k - 1) + 1
            letter = get_column_letter(first)
            slot = f"chart_function_{k}"
            data.cell(row=1, column=first, value=f'=IF(ISBLANK({slot}),"",{slot})')
            data.cell(
                row=2,
                column=first,
                value=f"=IFERROR(MATCH({slot},function_names,0),NA())",
            )
            for i, name in enumerate(
                ("size", "cost_specific", "low_specific", "high_specific")
            ):
                data.cell(row=3, column=first + i, value=name)
                source = f"Evaluation!${_E[name]}$2:${_E[name]}${last}"
                for j in range(1, self.n + 1):
                    pick = f"INDEX({source},({letter}$2-1)*{offset}+{j})"
                    if name.startswith(("low", "high")):
                        pick = f'IF({pick}="",NA(),{pick})'
                    data.cell(
                        row=3 + j,
                        column=first + i,
                        value=f"=IF(ISNA({letter}$2),NA(),{pick})",
                    )
            x = Reference(data, min_col=first, min_row=4, max_row=3 + self.n)
            for i, label in ((1, None), (2, "low"), (3, "high")):
                y = Reference(data, min_col=first + i, min_row=4, max_row=3 + self.n)
                series = Series(y, x)
                if label is None:
                    series.tx = SeriesLabel(strRef=StrRef(f"'ChartData'!${letter}$1"))
                else:
                    series.tx = SeriesLabel(v=f"slot {k} {label}")
                series.marker.symbol = "none"
                series.smooth = False
                self.chart_series.append(series)
        chart = ScatterChart()
        chart.title = "Specific investment cost"
        chart.style = 13
        units = {f.size_unit for f in self.functions}
        currencies = {currency_label(f.currency) for f in self.functions}
        unit = units.pop() if len(units) == 1 else "size unit"
        currency = currencies.pop() if len(currencies) == 1 else "currency"
        chart.x_axis.title = f"Size in {unit}"
        chart.y_axis.title = f"Specific cost in {currency}/{unit}"
        chart.x_axis.scaling.logBase = 10
        chart.x_axis.delete = False
        chart.y_axis.delete = False
        chart.width, chart.height = 28, 16
        for series in self.chart_series:
            chart.series.append(series)
        names.add_chart(chart, "A1")

    def write_readme(self, sheet: Worksheet) -> None:
        lines = _readme_lines(self)
        _write_rows(sheet, ([line] for line in lines))
        sheet.column_dimensions["A"].width = 120


def _readme_lines(builder: _Builder) -> list[str]:
    """Text of the ``README`` sheet, one line per row."""
    symbols = ["p1", "p2", "p3"]
    formulas = []
    for kind in FORM_FORMULAS:
        if kind == "piecewise_linear":
            text = (
                "linear interpolation between the support points in Tables; "
                "end segments extended linearly"
            )
        elif kind == "polynomial":
            text = form_formula(kind, "size", symbols) + "+..."
        else:
            count = {"linear": 2, "logarithmic": 2, "constant": 1}.get(kind, 3)
            text = form_formula(kind, "size", symbols[:count])
        formulas.append(f"  {kind}: {text}")
    static = [
        f"- {name}: {band.reason}"
        for name, band in zip(builder.names, builder.bands)
        if band is not None and not band.live
    ]
    currencies = sorted({currency_label(f.currency) for f in builder.functions})
    lines = [
        "Investment cost of energy technologies: workbook with live formulas",
        "",
        "Purpose",
        "Every cost value in Evaluation is a formula. Change the cells of Inputs "
        "or the columns size_from, size_to, probe_size, tax_rate, price_year and "
        "the parameter columns of Parameters, and the results are recalculated.",
        f"Monetary values are in the currency of each function ({', '.join(currencies)}).",
        "",
        "Calculation order (as in CostFunction.calculate_cost)",
        "1. size_used = size clamped to [size_min, size_max] unless extrapolate is TRUE.",
        "2. base = form(size_used), on the cost basis of the function "
        "(specific: currency per size unit; absolute: currency).",
        "3. Planning and installation: included but not wanted base*(1-share); "
        "not included but wanted base/(1-share); without a share unchanged.",
        "4. Band: low/high = cost*(1+Q(q)-shift); Q is the quantile of the relative "
        "deviation, shift its mean in the mean-preserving mode, else 0.",
        "5. Value-added tax removed (/(1+tax_rate)) unless include_tax is TRUE.",
        "6. Basis: an absolute form is divided by size_used; the absolute cost is "
        "the specific cost times size (outside the range the specific cost of "
        "the range limit applies to the requested size).",
        "7. The price factor multiplies the result.",
        "Fixed O&M cost per year: its form on size_used, basis conversion and price "
        "factor; no tax and no installation share are applied.",
        "Guards: size <= 0, size_from > size_to and q outside (0, 1) give #N/A.",
        "",
        "Formulas per form kind (p1, p2, ... are the parameter columns)",
        *formulas,
        "",
        "Years",
        "investment_year: year of installation, part of the identity of a function.",
        "price_year: price base of the parameters.",
        "target_year (Inputs): price year of the results; empty means no adjustment. "
        "price_factor = index(target_year)/index(price_year) from the PriceIndex sheet, "
        "whose rate of a year is the change against the previous year; years "
        "without a rate count as 0 %.",
        "",
        "Functions with static bands (numbers computed at export for the settings "
        f"include_installation={builder.include_installation}, "
        f"include_tax={builder.include_tax}, extrapolate=False, "
        f"q={builder.quantiles[0]}/{builder.quantiles[1]}, "
        f"target_year={builder.target_year}; they do not follow Inputs or size edits)",
        *(static or ["(none)"]),
        "",
        "Attribution and license",
    ]
    if builder.attribution:
        lines += [f"- {source}: {text}" for source, text in builder.attribution.items()]
    else:
        lines.append(
            "No attribution was given at export; check the license of each source "
            "before sharing this workbook."
        )
    return lines


def _build(
    functions: Iterable[CostFunction],
    *,
    sizes_per_function: int = 50,
    target_year: int | None = None,
    price_index: PriceIndex | None = None,
    quantiles: tuple[float, float] = (0.05, 0.95),
    distribution: str = "data",
    output_mode: OutputUncertaintyMode = OutputUncertaintyMode.RELATIVE_MEAN_PRESERVING,
    include_installation: bool = True,
    include_tax: bool = False,
    chart_slots: int = 6,
    attribution: Mapping[str, str] | None = None,
    origins: Sequence[str] | None = None,
) -> Workbook:
    """Check the options and build the workbook (see :func:`export_workbook`)."""
    items = list(functions)
    if not items:
        raise ValueError("The workbook needs at least one cost function.")
    if origins is not None and len(origins) != len(items):
        raise ValueError(
            f"origins needs one entry per function: got {len(origins)} for "
            f"{len(items)} functions."
        )
    names = [
        (f.key, "" if origins is None else origins[i]) for i, f in enumerate(items)
    ]
    if len(set(names)) != len(names):
        raise ValueError(
            "Two functions have the same key"
            + (" and origin" if origins is not None else "")
            + "; pass origins to tell functions of different data origins apart."
        )
    if sizes_per_function < 2:
        raise ValueError(f"sizes_per_function must be >= 2, got {sizes_per_function}.")
    if chart_slots < 1:
        raise ValueError(f"chart_slots must be >= 1, got {chart_slots}.")
    if not all(0.0 < q < 1.0 for q in quantiles) or len(quantiles) != 2:
        raise ValueError(f"quantiles must be two levels in (0, 1), got {quantiles}.")
    index = PriceIndex.default() if price_index is None else price_index
    builder = _Builder(
        items,
        sizes_per_function=sizes_per_function,
        target_year=target_year,
        price_index=index,
        quantiles=(float(quantiles[0]), float(quantiles[1])),
        distribution=distribution,
        output_mode=output_mode,
        include_installation=include_installation,
        include_tax=include_tax,
        chart_slots=chart_slots,
        attribution=attribution,
        origins=None if origins is None else [str(origin) for origin in origins],
    )
    if target_year is not None:
        valid = builder.valid_years
        if valid is None or not valid[0] <= target_year <= valid[1]:
            span = (
                "the price index has no rates"
                if valid is None
                else (f"valid target years are {valid[0]} to {valid[1]}")
            )
            raise ValueError(
                f"target_year {target_year} is outside the price index; {span}."
            )
    return builder.build()


def export_workbook(
    functions: Iterable[CostFunction],
    path: str | Path,
    *,
    sizes_per_function: int = 50,
    target_year: int | None = None,
    price_index: PriceIndex | None = None,
    quantiles: tuple[float, float] = (0.05, 0.95),
    distribution: str = "data",
    output_mode: OutputUncertaintyMode = OutputUncertaintyMode.RELATIVE_MEAN_PRESERVING,
    include_installation: bool = True,
    include_tax: bool = False,
    chart_slots: int = 6,
    attribution: Mapping[str, str] | None = None,
    origins: Sequence[str] | None = None,
) -> Path:
    """Write cost functions to an Excel workbook with live formulas.

    :param functions: Cost functions (any iterable, e.g. a registry); an
        :class:`UncertainCostFunction` brings its own output uncertainty.
    :param path: Target ``.xlsx`` file; overwritten if it exists.
    :param sizes_per_function: Points of the logarithmic size grid per
        function (>= 2); one probe row follows each grid.
    :param target_year: Price year of the results, the initial value of
        ``Inputs!target_year``; None writes an empty cell (no adjustment).
    :param price_index: Year-on-year rates; None uses
        :meth:`PriceIndex.default`.
    :param quantiles: Probability levels of the lower and upper band, each
        in (0, 1).
    :param distribution: How relative bounds become a distribution, see
        :func:`distribution_from_bounds`.
    :param output_mode: How the deviation acts on the cost for functions
        that are not :class:`UncertainCostFunction`.
    :param include_installation: Initial value of the input of that name.
    :param include_tax: Initial value of the input of that name.
    :param chart_slots: Number of functions the chart can show at once (>= 1).
    :param attribution: Attribution and license text by source name, written
        to ``README``.
    :param origins: Display text of the data origin of each function, in
        the order of ``functions``; written to the column ``origin`` of
        ``Parameters`` and, if the functions come from more than one origin,
        appended to the function names in brackets, so that functions with
        the same key from different origins can be told apart. None leaves
        the column empty.
    :return: ``path`` as :class:`Path`.
    :raises ValueError: For no functions, an invalid option, a
        ``target_year`` outside the price index (the message names the valid
        years: one before the first rate to the last rate), ``origins`` of
        another length than ``functions``, or two functions with the same
        key and origin.
    """
    book = _build(
        functions,
        sizes_per_function=sizes_per_function,
        target_year=target_year,
        price_index=price_index,
        quantiles=quantiles,
        distribution=distribution,
        output_mode=output_mode,
        include_installation=include_installation,
        include_tax=include_tax,
        chart_slots=chart_slots,
        attribution=attribution,
        origins=origins,
    )
    target = Path(path)
    book.save(target)
    logger.info("Wrote %s.", target)
    return target


def workbook_bytes(functions: Iterable[CostFunction], **options: Any) -> bytes:
    """Build the workbook of :func:`export_workbook` in memory.

    :param functions: Cost functions.
    :param options: Keyword options of :func:`export_workbook`.
    :return: Content of the ``.xlsx`` file, e.g. for a download.
    :raises ValueError: As :func:`export_workbook`.
    """
    buffer = io.BytesIO()
    _build(functions, **options).save(buffer)
    return buffer.getvalue()
