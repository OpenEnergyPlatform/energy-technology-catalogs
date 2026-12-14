"""Structure tests of the Excel workbook (no recalculation).

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import dataclasses
import io
import re
import zipfile

import openpyxl
import pytest

from energy_technology_catalogs.costs import (
    Distribution,
    DistributionKind,
    UncertainCostFunction,
)
from energy_technology_catalogs.costs.export import export_workbook, workbook_bytes


SHEETS = [
    "README",
    "Inputs",
    "Parameters",
    "Tables",
    "PriceIndex",
    "Evaluation",
    "ChartData",
    "Chart",
]
EVALUATION_HEADER = [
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
]
PARAMETER_PREFIX = [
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
    "form_kind",
]


@pytest.fixture
def functions(power_fn, absolute_fn, area_fn, all_kinds):
    return [power_fn, absolute_fn, area_fn, *all_kinds]


@pytest.fixture
def book(functions, index):
    data = workbook_bytes(functions, sizes_per_function=8, price_index=index)
    return openpyxl.load_workbook(io.BytesIO(data))


def header(sheet) -> list:
    return [cell.value for cell in sheet[1]]


def test_sheet_names_and_order(book):
    assert book.sheetnames == SHEETS


def test_header_rows(book):
    head = header(book["Parameters"])
    assert head[: len(PARAMETER_PREFIX)] == PARAMETER_PREFIX
    assert head[-5:] == ["dist", "d1", "d2", "d3", "shift"]
    for name in ("p1", "p3", "om_kind", "om_p1", "share_kind", "share_p1"):
        assert name in head
    assert header(book["Evaluation"]) == EVALUATION_HEADER
    assert header(book["PriceIndex"])[:3] == ["year", "rate", "index"]


def test_inputs_defined_names(book):
    names = set(book.defined_names)
    expected = {
        "target_year",
        "include_installation",
        "include_tax",
        "extrapolate",
        "q_low",
        "q_high",
    } | {f"chart_function_{i}" for i in range(1, 7)}
    assert expected <= names
    for name in expected:
        assert "Inputs!" in book.defined_names[name].attr_text


def test_parameters_rows_and_values(book, functions):
    sheet = book["Parameters"]
    head = header(sheet)
    rows = list(sheet.iter_rows(min_row=2, values_only=True))
    assert len(rows) == len(functions)
    first = head.index("p1")
    for row, function in zip(rows, functions):
        values = list(function.form.parameters().values())
        assert list(row[first : first + len(values)]) == pytest.approx(values)
        assert row[head.index("name")] == function.name
        assert row[head.index("form_kind")] == function.form.kind
        assert row[head.index("size_from")] == function.size_min
        assert row[head.index("size_to")] == function.size_max
        assert row[head.index("probe_size")] == pytest.approx(
            (function.size_min * function.size_max) ** 0.5
        )


def test_evaluation_rows_are_formulas(book, functions):
    rows = list(book["Evaluation"].iter_rows(min_row=2, values_only=True))
    assert len(rows) == (8 + 1) * len(functions)
    for row in rows:
        for column in ("size", "size_used", "base", "cost_specific", "cost_absolute"):
            value = row[EVALUATION_HEADER.index(column)]
            assert isinstance(value, str) and value.startswith("="), (column, value)
    assert [r[2] for r in rows[:9]] == ["grid"] * 8 + ["probe"]


def test_tables_hold_support_points(book, power_fn, absolute_fn):
    rows = list(book["Tables"].iter_rows(min_row=2, values_only=True))
    sizes = {
        (r[0], r[1]): [v for v in r[3:] if v is not None]
        for r in rows
        if r[2] == "sizes"
    }
    assert sizes[(1, "fixed_om")] == list(power_fn.fixed_om.sizes)
    assert sizes[(2, "installation_share")] == list(
        absolute_fn.installation_share.sizes
    )
    assert sizes[(10, "form")] == [20, 200, 800]
    values = [r for r in rows if r[2] == "values" and r[:2] == (1, "fixed_om")]
    assert all(str(v).startswith("=Parameters!") for v in values[0][3:6])


def test_chart_has_series_per_slot(functions, index):
    data = workbook_bytes(functions, price_index=index, chart_slots=4)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        charts = [n for n in archive.namelist() if n.startswith("xl/charts/chart")]
        assert len(charts) == 1
        xml = archive.read(charts[0]).decode("utf-8")
    assert len(re.findall(r"<(?:c:)?ser>", xml)) >= 2 * 4
    assert "logBase" in xml


def test_list_validations(book):
    sheet = book["Inputs"]
    by_formula = {}
    for validation in sheet.data_validations.dataValidation:
        assert validation.type == "list"
        for cell_range in validation.sqref.ranges:
            by_formula[str(cell_range)] = validation.formula1
    target = book.defined_names["target_year"].attr_text.split("!")[1]
    assert by_formula[target.replace("$", "")] == "pi_year"
    for i in range(1, 7):
        cell = book.defined_names[f"chart_function_{i}"].attr_text.split("!")[1]
        assert by_formula[cell.replace("$", "")] == "function_names"
    assert "Parameters!" in book.defined_names["function_names"].attr_text


def test_static_band_functions_listed_in_readme(power_fn, area_fn, index):
    sampled = dataclasses.replace(
        UncertainCostFunction.from_bounds(power_fn),
        technology="test_sampled",
        parameter_uncertainty={
            "coefficient": Distribution(
                DistributionKind.NORMAL, mean=3000.0, std_dev=150.0
            )
        },
    )
    lognormal = UncertainCostFunction(
        **{
            **vars(power_fn),
            "technology": "test_lognormal",
            "output_uncertainty": Distribution(
                DistributionKind.LOGNORMAL, mean=-2.0, std_dev=0.3
            ),
        }
    )
    data = workbook_bytes(
        [area_fn, sampled, lognormal], sizes_per_function=4, price_index=index
    )
    book = openpyxl.load_workbook(io.BytesIO(data))
    text = "\n".join(
        str(c) for row in book["README"].iter_rows(values_only=True) for c in row if c
    )
    assert sampled.name in text and lognormal.name in text
    assert area_fn.name not in text
    rows = list(book["Evaluation"].iter_rows(min_row=2, values_only=True))
    low = EVALUATION_HEADER.index("low_specific")
    assert isinstance(rows[0][low], str)  # area_fn: live formula
    assert all(isinstance(r[low], float) for r in rows[5:])  # static numbers
    assert all(r[low] < r[low + 1] for r in rows[5:])


def test_no_om_columns_blank_without_fixed_om(absolute_fn, index):
    data = workbook_bytes([absolute_fn], sizes_per_function=4, price_index=index)
    book = openpyxl.load_workbook(io.BytesIO(data))
    rows = list(book["Evaluation"].iter_rows(min_row=2, values_only=True))
    first_band = EVALUATION_HEADER.index("low_specific")
    for row in rows:
        assert all(value is None for value in row[first_band:])
    parameters = list(book["Parameters"].iter_rows(values_only=True))
    head = parameters[0]
    assert parameters[1][head.index("om_kind")] is None
    assert parameters[1][head.index("dist")] is None


def test_target_year_outside_index_raises(power_fn, index, tmp_path):
    with pytest.raises(ValueError, match="2019.*2025"):
        export_workbook(
            [power_fn], tmp_path / "x.xlsx", target_year=2030, price_index=index
        )


def test_target_year_written(power_fn, index):
    data = workbook_bytes([power_fn], target_year=2024, price_index=index)
    book = openpyxl.load_workbook(io.BytesIO(data))
    sheet, cell = book.defined_names["target_year"].attr_text.split("!")
    assert book[sheet][cell.replace("$", "")].value == 2024


def test_invalid_options_raise(power_fn, index):
    with pytest.raises(ValueError, match="sizes_per_function"):
        workbook_bytes([power_fn], sizes_per_function=1, price_index=index)
    with pytest.raises(ValueError, match="at least one"):
        workbook_bytes([], price_index=index)
    with pytest.raises(ValueError, match="quantiles"):
        workbook_bytes([power_fn], quantiles=(0.0, 0.9), price_index=index)


def test_export_workbook_writes_file(power_fn, index, tmp_path):
    path = export_workbook([power_fn], tmp_path / "costs.xlsx", price_index=index)
    assert path.is_file()
    assert openpyxl.load_workbook(path).sheetnames == SHEETS


def test_workbook_bytes_loads_with_openpyxl(power_fn):
    data = workbook_bytes([power_fn])
    assert data[:2] == b"PK"
    book = openpyxl.load_workbook(io.BytesIO(data))
    assert book["Parameters"].max_row == 2


def test_attribution_in_readme(power_fn, index):
    data = workbook_bytes(
        [power_fn],
        price_index=index,
        attribution={"synthetic A": "Invented source, CC-BY-4.0"},
    )
    book = openpyxl.load_workbook(io.BytesIO(data))
    text = " ".join(
        str(c) for row in book["README"].iter_rows(values_only=True) for c in row if c
    )
    assert "Invented source, CC-BY-4.0" in text
    assert "synthetic A" in text


def _parameters(data: bytes) -> list[dict]:
    sheet = openpyxl.load_workbook(io.BytesIO(data))["Parameters"]
    rows = list(sheet.iter_rows(values_only=True))
    return [dict(zip(rows[0], row)) for row in rows[1:]]


def test_origin_column_and_unique_names(power_fn, index):
    twin = dataclasses.replace(power_fn, tax_rate=0.07)
    assert twin.key == power_fn.key
    rows = _parameters(
        workbook_bytes([power_fn, twin], price_index=index, origins=["A", "B"])
    )
    assert [row["origin"] for row in rows] == ["A", "B"]
    assert rows[0]["name"] == f"{power_fn.name} [A]"
    assert rows[1]["name"] == f"{power_fn.name} [B]"

    plain = _parameters(workbook_bytes([power_fn], price_index=index))
    assert plain[0]["name"] == power_fn.name and plain[0]["origin"] is None

    single = _parameters(workbook_bytes([power_fn], price_index=index, origins=["A"]))
    assert single[0]["name"] == power_fn.name and single[0]["origin"] == "A"

    book = openpyxl.load_workbook(
        io.BytesIO(
            workbook_bytes([power_fn, twin], price_index=index, origins=["A", "B"])
        )
    )
    slots = [
        row[1]
        for row in book["Inputs"].iter_rows(values_only=True)
        if str(row[0]).startswith("chart_function_") and row[1]
    ]
    assert slots == [f"{power_fn.name} [A]", f"{power_fn.name} [B]"]
    names = [row[1] for row in book["Evaluation"].iter_rows(values_only=True)][1:]
    assert set(names) == set(slots)


def test_origins_length_mismatch_raises(power_fn, absolute_fn, index):
    with pytest.raises(ValueError, match="one entry per function"):
        workbook_bytes([power_fn, absolute_fn], price_index=index, origins=["A"])


def test_same_key_twice_needs_origins(power_fn, index):
    twin = dataclasses.replace(power_fn, tax_rate=0.07)
    with pytest.raises(ValueError, match="same key"):
        workbook_bytes([power_fn, twin], price_index=index)
    with pytest.raises(ValueError, match="same key and origin"):
        workbook_bytes([power_fn, twin], price_index=index, origins=["A", "A"])
