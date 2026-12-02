"""Tests of the packaged snapshot of the KWW-Technikkatalog.

The snapshot is converted with the adapter; the tests check counts and the
consistency of the catalog's own values (cost curve parameters against the
support points), not single catalog values.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import os
from collections import defaultdict

import numpy as np
import pandas as pd
import pytest

from energy_technology_catalogs.costs import CostBasis, PowerLaw
from energy_technology_catalogs.sources import KWWTechnikkatalogAdapter
from energy_technology_catalogs.sources.base import ConversionResult
from energy_technology_catalogs.sources.parsing import (
    FIXED_OM,
    INSTALLATION_SHARE,
    INVESTMENT_TOTAL,
    SIZE,
    MangledNumber,
    normalize_parameter_name,
    parse_german_number,
)
from energy_technology_catalogs.sources.units import normalize_size_unit


YEARS = {2026, 2030, 2035, 2040, 2045}
SUPPORT_REL_TOL = 1e-9


@pytest.fixture(scope="module")
def adapter() -> KWWTechnikkatalogAdapter:
    return KWWTechnikkatalogAdapter()


@pytest.fixture(scope="module")
def snapshot(adapter: KWWTechnikkatalogAdapter) -> pd.DataFrame:
    return adapter.fetch("snapshot")


@pytest.fixture(scope="module")
def result(
    adapter: KWWTechnikkatalogAdapter, snapshot: pd.DataFrame
) -> ConversionResult:
    return adapter.to_cost_functions(snapshot)


def support_points(
    adapter: KWWTechnikkatalogAdapter, snapshot: pd.DataFrame, key: str
) -> dict[str, list[tuple[float, float]]]:
    """Support points ``(size in the normalised unit, value)`` by technology."""
    rows = snapshot.assign(key=snapshot["parameter"].map(normalize_parameter_name))
    rows = rows[rows["jahr"] == "2026"]
    points: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for (technologie, _), group in rows.groupby(["technologie", "dimensionierung"]):
        unit = group["dimensionierungseinheit"].iloc[0]
        size_rows = group[(group["key"] == SIZE) & (group["einheit"] == unit)]
        value_rows = group[group["key"] == key]
        if len(size_rows) != 1 or len(value_rows) != 1:
            continue
        size = parse_german_number(size_rows["wert"].iloc[0])
        value = parse_german_number(value_rows["wert"].iloc[0])
        technology = adapter.mapping[technologie].technology
        points[technology].append((size * normalize_size_unit(unit)[1], value))
    return points


def test_snapshot_has_191_functions_and_no_errors(result: ConversionResult) -> None:
    assert len(result.functions) == 191
    assert result.errors() == []


def test_technologies_and_years(result: ConversionResult) -> None:
    years: dict[str, set[int]] = defaultdict(set)
    for function in result.functions:
        years[function.technology].add(function.investment_year)
    assert len(years) == 39
    assert sum(found == YEARS for found in years.values()) == 38
    assert sum(found == {2026} for found in years.values()) == 1


def test_functions_are_absolute_power_laws_in_normalised_units(
    result: ConversionResult,
) -> None:
    for function in result.functions:
        assert isinstance(function.form, PowerLaw)
        assert function.form.offset == 0.0
        assert function.cost_basis is CostBasis.ABSOLUTE
        assert function.size_unit in {"kW", "l", "m3", "m2", "l/min"}
        assert function.price_year == 2026
        assert function.currency == "EUR"


def test_parameters_reproduce_support_points(result: ConversionResult) -> None:
    assert [issue for issue in result.issues if issue.severity == "warning"] == []


def test_only_the_fitted_technology_has_an_info_issue(
    result: ConversionResult,
) -> None:
    assert len(result.issues) == 1
    assert result.issues[0].severity == "info"
    assert result.issues[0].parameter == INVESTMENT_TOTAL


@pytest.mark.parametrize(
    ("key", "scale"), [(INSTALLATION_SHARE, 0.01), (FIXED_OM, 1.0)]
)
def test_share_and_om_forms_reproduce_support_points(
    adapter: KWWTechnikkatalogAdapter,
    snapshot: pd.DataFrame,
    result: ConversionResult,
    key: str,
    scale: float,
) -> None:
    points = support_points(adapter, snapshot, key)
    functions = {f.technology: f for f in result.functions if f.investment_year == 2026}
    assert set(points) == set(functions)
    for technology, function in functions.items():
        form = (
            function.installation_share
            if key == INSTALLATION_SHARE
            else function.fixed_om
        )
        assert form is not None
        sizes = np.array([size for size, _ in points[technology]])
        values = np.array([value for _, value in points[technology]]) * scale
        np.testing.assert_allclose(
            form.evaluate(sizes), values, rtol=SUPPORT_REL_TOL, err_msg=technology
        )


def test_snapshot_file_has_no_mangled_or_damaged_values(snapshot: pd.DataFrame) -> None:
    for text in snapshot["wert"]:
        try:
            parse_german_number(text)
        except MangledNumber:
            pytest.fail(f"mangled value {text!r}")
    for column in ("einheit", "dimensionierungseinheit"):
        assert not snapshot[column].fillna("").str.contains("�").any()


def test_snapshot_holds_only_rows_the_adapter_reads(
    adapter: KWWTechnikkatalogAdapter, snapshot: pd.DataFrame
) -> None:
    assert len(adapter.select_rows(snapshot)) == len(snapshot)


@pytest.mark.network
def test_live_table_matches_snapshot(
    adapter: KWWTechnikkatalogAdapter, snapshot: pd.DataFrame
) -> None:
    if os.environ.get("ETC_NETWORK_TESTS") != "1":
        pytest.skip("set ETC_NETWORK_TESTS=1 to compare with the live table")
    live = adapter.select_rows(adapter.fetch("oep"))
    columns = ["uid", "wert", "einheit", "dimensionierungseinheit"]
    pd.testing.assert_frame_equal(
        live.sort_values("uid")[columns].reset_index(drop=True),
        snapshot.sort_values("uid")[columns].reset_index(drop=True),
    )
