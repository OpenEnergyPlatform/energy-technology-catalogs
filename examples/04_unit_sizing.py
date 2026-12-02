"""Splitting a total size into units.

Divides a total size into units with the four strategies of ``split_size`` and
with the lower-level functions, and reads the unit sizes and costs from a
``SizeSplit``. All numbers are invented.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

# %% Imports
from energy_technology_catalogs.costs import (
    CostFunction,
    PowerLaw,
    SizeSplit,
    TechnologyType,
    split_equal,
    split_logarithmic,
    split_optimal,
    split_size,
)


# %% A boiler valid from 10 to 100 kW, specific cost in EUR/kW
boiler = CostFunction(
    technology="test_boiler",
    source="synthetic A",
    technology_type=TechnologyType.BIOMASS_BOILER,
    size_unit="kW",
    investment_year=2025,
    size_min=10.0,
    size_max=100.0,
    form=PowerLaw(0.0, 1000.0, -0.5),
)
boiler.calculate_cost(100.0, specific=False)  # EUR for one 100 kW unit

# %% split_size with the strategy "single_unit": one unit, even outside the range
single = split_size(boiler, 250.0, "single_unit")
single.unit_sizes, single.total_cost  # kW, EUR

# %% split_size with "equal": the fewest equal units not larger than size_max
equal = split_size(boiler, 250.0, "equal")
equal.unit_sizes, equal.total_cost

# %% split_size with "logarithmic": log-spaced sizes scaled to the total
split_size(boiler, 250.0, "logarithmic").unit_sizes

# %% split_size with "optimal": the number of equal units with the lowest cost
split_size(boiler, 250.0, "optimal").strategy

# %% SizeSplit: strategy, unit sizes (kW), unit costs (EUR), total cost (EUR)
result: SizeSplit = split_size(boiler, 250.0, "equal", include_tax=True)
result.strategy, result.unit_costs, result.total_cost

# %% split_equal: sizes of equal units for a total size and a maximum unit size
split_equal(250.0, 100.0)

# %% split_logarithmic: log-spaced sizes between size_min and size_max
split_logarithmic(250.0, 10.0, 100.0)

# %% split_optimal: sizes of the cheapest equal split, from the cost function
split_optimal(boiler, 250.0)
