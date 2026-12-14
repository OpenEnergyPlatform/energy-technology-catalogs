"""Price adjustment with a price index.

Moves costs and cost functions between price years with a ``PriceIndex``,
built from rates, from index values or from a file. All numbers are invented.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

# %% Imports
import tempfile
from pathlib import Path

from energy_technology_catalogs.costs import (
    Constant,
    CostFunction,
    PowerLaw,
    PriceIndex,
    TechnologyType,
)


# %% PriceIndex: yearly price change as a fraction of the previous year
index = PriceIndex({2021: 0.03, 2022: 0.10, 2023: 0.01})
index

# %% PriceIndex.from_index_values: rates from index values (any base year)
from_values = PriceIndex.from_index_values({2020: 100.0, 2021: 103.0, 2022: 113.3})
from_values.factor(2020, 2022)

# %% PriceIndex.from_file: a CSV with the columns year and rate
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "rates.csv"
    path.write_text("year;rate\n2021;0.03\n2022;0.10\n2023;0.01\n", encoding="utf-8")
    from_file = PriceIndex.from_file(path)
from_file.factor(2020, 2023)

# %% PriceIndex.default: packaged producer price index (Destatis, 1950-2025)
PriceIndex.default().factor(2015, 2020)

# %% PriceIndex.factor: price factor between two years (dimensionless)
index.factor(2020, 2023), index.factor(2023, 2020)

# %% PriceIndex.adjust_cost: a cost from one price year to another
index.adjust_cost(1000.0, 2020, 2023)  # EUR at 2023 prices

# %% PriceIndex.adjust_function: investment and O&M forms scaled, price_year set
boiler = CostFunction(
    technology="test_boiler",
    source="synthetic A",
    technology_type=TechnologyType.BIOMASS_BOILER,
    size_unit="kW",
    investment_year=2025,
    size_min=10.0,
    size_max=100.0,
    form=PowerLaw(0.0, 1000.0, -0.5),  # EUR/kW at 2020 prices
    installation_included=True,
    installation_share=Constant(0.4),
    tax_rate=0.19,
    price_year=2020,
)
adjusted = index.adjust_function(boiler, 2023)
adjusted.price_year, adjusted.calculate_cost(25.0) / boiler.calculate_cost(25.0)
