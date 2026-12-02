"""Synthetic cost functions for the export tests.

All values are invented; none is taken from a catalog.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import pytest

from energy_technology_catalogs.costs import (
    Constant,
    CostBasis,
    CostFunction,
    Exponential,
    Linear,
    Logarithmic,
    PiecewiseLinear,
    Polynomial,
    PowerLaw,
    PriceIndex,
    TechnologyType,
)


TYPE = next(iter(TechnologyType))


@pytest.fixture
def power_fn() -> CostFunction:
    """Specific power law with O&M table, included share, tax and bounds."""
    return CostFunction(
        technology="test_heat_pump",
        source="synthetic A",
        technology_type=TYPE,
        size_unit="kW",
        investment_year=2025,
        size_min=10.0,
        size_max=1000.0,
        form=PowerLaw(0.0, 3000.0, -0.25),
        cost_basis=CostBasis.SPECIFIC,
        fixed_om=PiecewiseLinear.from_points([10, 100, 1000], [40, 25, 15]),
        installation_included=True,
        installation_share=Constant(0.3),
        tax_rate=0.19,
        uncertainty_lower=-0.2,
        uncertainty_upper=0.2,
        price_year=2020,
    )


@pytest.fixture
def absolute_fn() -> CostFunction:
    """Absolute power law with a piecewise share, no bounds, no O&M."""
    return CostFunction(
        technology="test_heat_pump",
        source="synthetic B",
        technology_type=TYPE,
        size_unit="kW",
        investment_year=2025,
        size_min=10.0,
        size_max=1000.0,
        form=PowerLaw(0.0, 5000.0, 0.8),
        cost_basis=CostBasis.ABSOLUTE,
        installation_included=False,
        installation_share=PiecewiseLinear.from_points([10, 1000], [0.4, 0.2]),
        price_year=2022,
    )


@pytest.fixture
def area_fn() -> CostFunction:
    """Linear specific cost per m2."""
    return CostFunction(
        technology="test_collector",
        source="synthetic C",
        technology_type=TYPE,
        size_unit="m2",
        investment_year=2024,
        size_min=10.0,
        size_max=5000.0,
        form=Linear(200.0, -0.01),
        uncertainty_lower=-0.1,
        uncertainty_upper=0.3,
    )


FORMS = {
    "power_law": PowerLaw(50.0, 2000.0, -0.3),
    "linear": Linear(500.0, -0.2),
    "polynomial": Polynomial((600.0, -0.5, 0.0002)),
    "logarithmic": Logarithmic(900.0, -60.0),
    "exponential": Exponential(100.0, 400.0, -0.002),
    "constant": Constant(350.0),
    "piecewise_linear": PiecewiseLinear.from_points([20, 200, 800], [700, 400, 250]),
}


@pytest.fixture
def all_kinds() -> list[CostFunction]:
    """One specific function per form kind, each positive on 10-1000."""
    return [
        CostFunction(
            technology=f"test_{kind}",
            source="synthetic D",
            technology_type=TYPE,
            size_unit="kW",
            investment_year=2025,
            size_min=10.0,
            size_max=1000.0,
            form=form,
            installation_included=True,
            installation_share=Constant(0.25),
            tax_rate=0.07,
            uncertainty_lower=-0.15,
            uncertainty_upper=0.25,
            price_year=2021,
        )
        for kind, form in FORMS.items()
    ]


@pytest.fixture
def index() -> PriceIndex:
    """Invented year-on-year rates 2020-2025."""
    return PriceIndex(
        {2020: 0.02, 2021: 0.03, 2022: 0.10, 2023: 0.01, 2024: 0.02, 2025: 0.02}
    )
