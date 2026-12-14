"""Recalculate exported workbooks with LibreOffice and compare with Python.

The module is skipped when no LibreOffice executable is found. Set
``ETC_SOFFICE`` to the path of ``soffice`` to use a specific installation.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import dataclasses
import os
import shutil
import subprocess
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import openpyxl
import pytest

from energy_technology_catalogs.costs import (
    CostBasis,
    CostFunction,
    OutputUncertaintyMode,
    PiecewiseLinear,
    PowerLaw,
    UncertainCostFunction,
)
from energy_technology_catalogs.costs.export import export_workbook


WINDOWS_SOFFICE = Path(r"C:\Program Files\LibreOffice\program\soffice.exe")
REL = 1e-6
RECALC_PROFILE = """<?xml version="1.0" encoding="UTF-8"?>
<oor:items xmlns:oor="http://openoffice.org/2001/registry" \
xmlns:xs="http://www.w3.org/2001/XMLSchema" \
xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
<item oor:path="/org.openoffice.Office.Calc/Formula/Load">\
<prop oor:name="OOXMLRecalcMode" oor:op="fuse"><value>0</value></prop></item>
</oor:items>
"""


def find_soffice() -> str | None:
    """Path of the LibreOffice executable, or None.

    :return: ``ETC_SOFFICE`` if set, else ``soffice`` on the PATH, else the
        default Windows installation path if it exists.
    """
    configured = os.environ.get("ETC_SOFFICE")
    if configured:
        return configured
    found = shutil.which("soffice")
    if found:
        return found
    return str(WINDOWS_SOFFICE) if WINDOWS_SOFFICE.is_file() else None


SOFFICE = find_soffice()
pytestmark = pytest.mark.skipif(SOFFICE is None, reason="LibreOffice not found")


def recalculate_many(paths: Sequence[Path]) -> list[Path]:
    """Recalculate workbooks with LibreOffice in one headless run.

    :param paths: Workbooks to recalculate; their file names must differ.
    :return: Paths of the recalculated copies, in the order given.
    """
    root = paths[0].parent / "recalc"
    profile = root / "profile"
    (profile / "user").mkdir(parents=True, exist_ok=True)
    (profile / "user" / "registrymodifications.xcu").write_text(
        RECALC_PROFILE, encoding="utf-8"
    )
    out = root / "out"
    out.mkdir(exist_ok=True)
    assert SOFFICE is not None
    subprocess.run(
        [
            SOFFICE,
            "--headless",
            f"-env:UserInstallation={profile.as_uri()}",
            "--convert-to",
            "xlsx",
            "--outdir",
            str(out),
            *[str(p) for p in paths],
        ],
        check=True,
        capture_output=True,
        timeout=120,
    )
    results = [out / p.name for p in paths]
    for result in results:
        assert result.is_file(), f"LibreOffice wrote no {result.name}"
    return results


def recalculate(path: Path) -> Path:
    """Recalculate one workbook with LibreOffice.

    :param path: Workbook to recalculate.
    :return: Path of the recalculated copy.
    """
    return recalculate_many([path])[0]


def edit(path: Path, inputs: Mapping[str, Any], parameters: Mapping) -> None:
    """Change named input cells and ``Parameters`` cells of a workbook.

    :param path: Workbook, changed in place.
    :param inputs: New values by defined name.
    :param parameters: New values by ``(function number, column name)``.
    """
    book = openpyxl.load_workbook(path)
    for name, value in inputs.items():
        sheet, cell = book.defined_names[name].attr_text.split("!")
        book[sheet][cell.replace("$", "")] = value
    sheet = book["Parameters"]
    head = [c.value for c in sheet[1]]
    for (number, column), value in parameters.items():
        sheet.cell(row=number + 1, column=head.index(column) + 1, value=value)
    book.save(path)


@pytest.fixture
def evaluate(tmp_path):
    """Export, optionally edit, recalculate and read workbooks.

    Each case is ``(functions, export options, input edits, parameter
    edits)``; all cases are recalculated in one LibreOffice run.
    """

    def run(cases: Sequence[tuple]) -> list[list[dict]]:
        paths = []
        for number, (functions, options, inputs, parameters) in enumerate(cases):
            path = export_workbook(
                functions, tmp_path / f"case{number}.xlsx", **options
            )
            if inputs or parameters:
                edit(path, inputs, parameters)
            paths.append(path)
        books = []
        for result in recalculate_many(paths):
            sheet = openpyxl.load_workbook(result, data_only=True)["Evaluation"]
            rows = list(sheet.iter_rows(values_only=True))
            books.append([dict(zip(rows[0], row)) for row in rows[1:]])
        return books

    return run


def is_number(value: Any) -> bool:
    """True for a computed number (LibreOffice writes whole numbers as int)."""
    return isinstance(value, int | float) and not isinstance(value, bool)


def blocks(rows: list[dict], n_functions: int) -> list[list[dict]]:
    size = len(rows) // n_functions
    return [rows[i * size : (i + 1) * size] for i in range(n_functions)]


def check_cost(
    function: CostFunction,
    rows: list[dict],
    factor: float,
    *,
    include_installation: bool = True,
    include_tax: bool = False,
    extrapolate: bool = False,
) -> None:
    """Compare cost columns of one function block with ``calculate_cost``."""
    flags = {
        "include_installation": include_installation,
        "include_tax": include_tax,
        "extrapolate": extrapolate,
    }
    for row in rows:
        size = row["size"]
        assert is_number(size), row
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            specific = function.calculate_cost(size, **flags) * factor
            absolute = function.calculate_cost(size, specific=False, **flags) * factor
        assert row["cost_specific"] == pytest.approx(specific, rel=REL), row
        assert row["cost_absolute"] == pytest.approx(absolute, rel=REL), row
        assert row["price_factor"] == pytest.approx(factor, rel=REL)


def test_cost_matches_python_all_kinds(evaluate, all_kinds, index):
    functions = all_kinds + [
        dataclasses.replace(
            f, technology=f"{f.technology}_abs", cost_basis=CostBasis.ABSOLUTE
        )
        for f in all_kinds
    ]
    options = {"sizes_per_function": 6, "price_index": index, "target_year": 2025}
    (rows,) = evaluate([(functions, options, {}, {})])
    assert len(rows) == 7 * len(functions)
    for function, block in zip(functions, blocks(rows, len(functions))):
        assert [r["row_kind"] for r in block] == ["grid"] * 6 + ["probe"]
        check_cost(function, block, index.factor(function.price_year, 2025))


def test_switches(evaluate, power_fn, absolute_fn, index):
    functions = [power_fn, absolute_fn]
    options = {"sizes_per_function": 4, "price_index": index, "target_year": 2025}
    probe = {(1, "probe_size"): 3000.0, (2, "probe_size"): 2.0}
    cases = [
        ({"include_installation": False}, {}, {"include_installation": False}, 2025),
        ({"include_tax": True}, {}, {"include_tax": True}, 2025),
        ({"extrapolate": True}, probe, {"extrapolate": True}, 2025),
        ({"target_year": 2021}, {}, {}, 2021),
        ({"target_year": None}, {}, {}, None),
    ]
    results = evaluate([(functions, options, c[0], c[1]) for c in cases])
    for (_, _, flags, year), rows in zip(cases, results):
        for function, block in zip(functions, blocks(rows, 2)):
            factor = 1.0 if year is None else index.factor(function.price_year, year)
            check_cost(function, block, factor, **flags)
    extrapolated = results[2]
    assert extrapolated[4]["size_used"] == pytest.approx(3000.0)


def test_probe_outside_range_clamps(evaluate, power_fn, absolute_fn, index):
    functions = [power_fn, absolute_fn]
    options = {"sizes_per_function": 3, "price_index": index}
    edits = {(1, "probe_size"): 5000.0, (2, "probe_size"): 2.0}
    (rows,) = evaluate([(functions, options, {}, edits)])
    first, second = blocks(rows, 2)
    assert first[-1]["size"] == pytest.approx(5000.0)
    assert first[-1]["size_used"] == pytest.approx(1000.0)
    assert second[-1]["size_used"] == pytest.approx(10.0)
    check_cost(power_fn, first, 1.0)
    check_cost(absolute_fn, second, 1.0)


@pytest.mark.parametrize(
    "mode",
    [OutputUncertaintyMode.RELATIVE, OutputUncertaintyMode.RELATIVE_MEAN_PRESERVING],
)
def test_bands_four_distributions_two_modes(evaluate, power_fn, area_fn, index, mode):
    functions = [power_fn, area_fn]
    kinds = ["uniform", "triangular", "normal", "laplace"]
    quantiles = (0.1, 0.8)
    cases = [
        (
            functions,
            {
                "sizes_per_function": 3,
                "price_index": index,
                "target_year": 2024,
                "distribution": kind,
                "output_mode": mode,
                "quantiles": quantiles,
            },
            {},
            {},
        )
        for kind in kinds
    ]
    for kind, rows in zip(kinds, evaluate(cases)):
        for function, block in zip(functions, blocks(rows, 2)):
            uncertain = UncertainCostFunction.from_bounds(function, kind, mode)
            assert uncertain is not None
            factor = index.factor(function.price_year, 2024)
            for row in block:
                q = uncertain.cost_quantiles(row["size"], quantiles)
                assert row["low_specific"] == pytest.approx(q[0.1] * factor, rel=REL)
                assert row["high_specific"] == pytest.approx(q[0.8] * factor, rel=REL)
                q_abs = uncertain.cost_quantiles(row["size"], quantiles, specific=False)
                assert row["low_absolute"] == pytest.approx(
                    q_abs[0.1] * factor, rel=REL
                )
                assert row["high_absolute"] == pytest.approx(
                    q_abs[0.8] * factor, rel=REL
                )


def test_fixed_om_piecewise(evaluate, power_fn, index):
    absolute_om = dataclasses.replace(
        power_fn,
        source="synthetic E",
        cost_basis=CostBasis.ABSOLUTE,
        form=power_fn.form.scaled(10.0),
        fixed_om=PiecewiseLinear.from_points([10, 300, 1000], [500, 6000, 14000]),
    )
    functions = [power_fn, absolute_om]
    options = {"sizes_per_function": 5, "price_index": index, "target_year": 2023}
    edits = {(1, "probe_size"): 2500.0, (2, "probe_size"): 4.0}
    cases = [
        (functions, options, {}, edits),
        (functions, options, {"extrapolate": True}, edits),
    ]
    for extrapolate, rows in zip((False, True), evaluate(cases)):
        for function, block in zip(functions, blocks(rows, 2)):
            factor = index.factor(function.price_year, 2023)
            for row in block:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    specific = function.calculate_fixed_om(
                        row["size"], extrapolate=extrapolate
                    )
                    absolute = function.calculate_fixed_om(
                        row["size"], specific=False, extrapolate=extrapolate
                    )
                assert row["fixed_om_specific"] == pytest.approx(
                    specific * factor, rel=REL
                )
                assert row["fixed_om_absolute"] == pytest.approx(
                    absolute * factor, rel=REL
                )


def test_guards_give_na(evaluate, power_fn, area_fn, index):
    functions = [power_fn, area_fn]
    options = {"sizes_per_function": 3, "price_index": index}
    edits = {
        (1, "probe_size"): 0.0,
        (2, "size_from"): 4000.0,
        (2, "size_to"): 20.0,
    }
    cases = [
        (functions, options, {}, edits),
        (functions, options, {"q_low": 0.0, "q_high": 1.5}, {}),
    ]
    edited, bad_q = evaluate(cases)
    first, second = blocks(edited, 2)
    probe = first[-1]
    for column in ("size", "cost_specific", "low_specific", "fixed_om_specific"):
        assert probe[column] == "#N/A", (column, probe[column])
    assert is_number(first[0]["cost_specific"])  # positive control
    for row in second[:-1]:
        assert row["size"] == "#N/A"
        assert row["cost_absolute"] == "#N/A"
    assert is_number(second[-1]["cost_specific"])  # probe unaffected
    for row in bad_q:
        if row["low_specific"] is None:
            continue
        assert row["low_specific"] == "#N/A"
        assert row["high_absolute"] == "#N/A"
        assert is_number(row["cost_specific"])


def test_two_origins_recalculate(evaluate, power_fn, index):
    twin = dataclasses.replace(power_fn, form=PowerLaw(0.0, 4200.0, -0.3))
    assert twin.key == power_fn.key
    options = {
        "sizes_per_function": 5,
        "price_index": index,
        "origins": ["A", "B"],
    }
    (rows,) = evaluate([([power_fn, twin], options, {}, {})])
    first, second = blocks(rows, 2)
    assert {row["name"] for row in first} == {f"{power_fn.name} [A]"}
    assert {row["name"] for row in second} == {f"{power_fn.name} [B]"}
    check_cost(power_fn, first, 1.0)
    check_cost(twin, second, 1.0)
