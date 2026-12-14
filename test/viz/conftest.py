"""Shared fixtures of the plot and explorer tests; all numbers are invented.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

from typing import Any

import pytest

from energy_technology_catalogs.costs import (
    Constant,
    CostBasis,
    CostFunction,
    CostFunctionRegistry,
    Exponential,
    Linear,
    Logarithmic,
    PiecewiseLinear,
    Polynomial,
    PowerLaw,
    PriceIndex,
    TechnologyType,
)


def pytest_configure(config):
    """Register the marker of the browser tests."""
    config.addinivalue_line("markers", "e2e: test that drives a browser")


@pytest.fixture(scope="session")
def browser():
    """Chromium of Playwright, shared by the browser tests (skipped without it)."""
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as playwright:
        chromium = playwright.chromium.launch()
        yield chromium
        chromium.close()


def make_function(**overrides) -> CostFunction:
    """Synthetic cost function for 10 to 1000 kW; ``overrides`` replace fields."""
    fields: dict[str, Any] = dict(
        technology="test_heat_pump",
        source="synthetic A",
        technology_type=TechnologyType.HEAT_PUMP,
        size_unit="kW",
        investment_year=2025,
        size_min=10.0,
        size_max=1000.0,
        form=PowerLaw(0.0, 3000.0, -0.25),
        price_year=2020,
    )
    fields.update(overrides)
    return CostFunction(**fields)


@pytest.fixture
def power_fn() -> CostFunction:
    """Specific power law with tax, bounds, fixed O&M and included installation."""
    return make_function(
        fixed_om=PiecewiseLinear.from_points([10, 100, 1000], [40, 25, 15]),
        installation_included=True,
        installation_share=Constant(0.3),
        tax_rate=0.19,
        uncertainty_lower=-0.2,
        uncertainty_upper=0.2,
    )


@pytest.fixture
def absolute_fn() -> CostFunction:
    """Absolute power law with a size-dependent installation share, no bounds."""
    return make_function(
        source="synthetic B",
        form=PowerLaw(0.0, 5000.0, 0.8),
        cost_basis=CostBasis.ABSOLUTE,
        installation_included=False,
        installation_share=PiecewiseLinear.from_points([10, 1000], [0.4, 0.2]),
    )


@pytest.fixture
def area_fn() -> CostFunction:
    """Linear specific cost of a collector field for 10 to 5000 m2."""
    return make_function(
        technology="test_collector",
        technology_type=TechnologyType.SOLAR_THERMAL,
        size_unit="m2",
        size_max=5000.0,
        form=Linear(200.0, -0.01),
    )


@pytest.fixture
def all_kinds() -> list[CostFunction]:
    """One function per form kind, each positive for 10 to 1000 kW."""
    forms = [
        PowerLaw(50.0, 3000.0, -0.25),
        Linear(900.0, -0.5),
        Polynomial((900.0, -0.8, 0.0004)),
        Logarithmic(1500.0, -150.0),
        Exponential(300.0, 700.0, -0.004),
        Constant(650.0),
        PiecewiseLinear.from_points([10, 100, 1000], [1200, 800, 500]),
    ]
    return [
        make_function(technology=f"test_{form.kind}", source="synthetic K", form=form)
        for form in forms
    ]


@pytest.fixture
def index() -> PriceIndex:
    """Price index with yearly rates for 2020 to 2025."""
    return PriceIndex(
        {2020: 0.02, 2021: 0.03, 2022: 0.10, 2023: 0.01, 2024: 0.02, 2025: 0.02}
    )


@pytest.fixture
def registry(power_fn, absolute_fn, area_fn, all_kinds) -> CostFunctionRegistry:
    """Registry with all synthetic functions."""
    result = CostFunctionRegistry()
    result.extend([power_fn, absolute_fn, area_fn, *all_kinds])
    return result


OEP = "kww_technikkatalog:oep"
SNAPSHOT = "kww_technikkatalog:snapshot"
INVENTED_ATTRIBUTION = {
    "title": "Invented catalog",
    "license": "CC0-1.0",
    "attribution": "Invented data",
    "url": "https://example.org/table",
}


def two_catalogs() -> dict[str, CostFunctionRegistry]:
    """Two dummy catalog readings that differ in one function.

    Both hold ``test_chp`` (equal) and ``test_store`` (another coefficient in
    the snapshot); only the OEP reading holds ``test_grid``.
    """
    oep, snapshot = CostFunctionRegistry(), CostFunctionRegistry()
    chp = make_function(technology="test_chp", source="catalog X")
    oep.add(chp)
    snapshot.add(chp)
    oep.add(make_function(technology="test_store", source="catalog X"))
    snapshot.add(
        make_function(
            technology="test_store",
            source="catalog X",
            form=PowerLaw(0.0, 2600.0, -0.25),
        )
    )
    oep.add(make_function(technology="test_grid", source="catalog X"))
    return {OEP: oep, SNAPSHOT: snapshot}


def fake_load_origin(registries, failed=(), calls=None):
    """Replacement of ``state.load_origin`` serving dummy catalog origins.

    :param registries: Registry by origin name.
    :param failed: Origin names that fail to load.
    :param calls: List the requested names are appended to.
    """
    from energy_technology_catalogs.costs import OriginInfo
    from energy_technology_catalogs.costs.viz.explorer import state

    def load(name):
        if calls is not None:
            calls.append(name)
        label = state.catalog_label(name)
        if name in failed or name not in registries:
            info = OriginInfo(
                name,
                label,
                "catalog",
                attribution=INVENTED_ATTRIBUTION,
                message="Loading failed: OEP unavailable: offline",
                failed=True,
            )
            return info, CostFunctionRegistry()
        registry = registries[name]
        info = OriginInfo(
            name,
            label,
            "catalog",
            attribution=INVENTED_ATTRIBUTION,
            n_issues=1,
            message=f"Loaded {len(registry)} cost functions (conversion notes: 1).",
        )
        return info, registry

    return load


@pytest.fixture
def catalogs(monkeypatch) -> dict[str, CostFunctionRegistry]:
    """Two dummy catalog origins served by a replaced ``state.load_origin``."""
    from energy_technology_catalogs.costs.viz.explorer import state

    registries = two_catalogs()
    monkeypatch.setattr(state, "load_origin", fake_load_origin(registries))
    return registries
