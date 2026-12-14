"""Uncertainty of cost functions.

Builds distributions, derives an uncertain cost function from relative bounds,
and reads cost quantiles and Monte Carlo samples from it. All numbers are
invented.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

# %% Imports
from energy_technology_catalogs.costs import (
    CostFunction,
    Distribution,
    DistributionKind,
    OutputUncertaintyMode,
    PowerLaw,
    TechnologyType,
    UncertainCostFunction,
    distribution_from_bounds,
)


# %% A cost function with relative bounds of -20 % and +20 % of the net cost
boiler = CostFunction(
    technology="test_boiler",
    source="synthetic A",
    technology_type=TechnologyType.BIOMASS_BOILER,
    size_unit="kW",
    investment_year=2025,
    size_min=10.0,
    size_max=100.0,
    form=PowerLaw(0.0, 1000.0, -0.5),  # EUR/kW, gross
    uncertainty_lower=-0.2,
    uncertainty_upper=0.2,
)
boiler.calculate_cost(25.0)  # EUR/kW

# %% Distribution: normal, with mean and standard deviation (here in EUR/kW)
Distribution(DistributionKind.NORMAL, mean=200.0, std_dev=20.0)

# %% Distribution.quantiles: quantiles of a distribution
Distribution(DistributionKind.UNIFORM, lower=-0.2, upper=0.2).quantiles([0.05, 0.95])

# %% distribution_from_bounds: deviation distribution from relative bounds
distribution_from_bounds(-0.2, 0.2)  # uniform
distribution_from_bounds(-0.2, 0.3, "data")  # triangular, mode at zero

# %% distribution_from_bounds with a coverage: normal distribution covering 90 %
distribution_from_bounds(-0.2, 0.2, "normal", 0.90)

# %% UncertainCostFunction.from_bounds: output uncertainty from the bounds
uncertain = UncertainCostFunction.from_bounds(
    boiler, "data", OutputUncertaintyMode.RELATIVE_MEAN_PRESERVING
)
assert uncertain is not None  # None only if both bounds are zero
uncertain.output_uncertainty

# %% OutputUncertaintyMode: how the deviation acts on the gross cost
[mode.value for mode in OutputUncertaintyMode]

# %% UncertainCostFunction.cost_quantiles: analytical quantiles (EUR/kW)
uncertain.cost_quantiles(25.0, [0.05, 0.5, 0.95])

# %% UncertainCostFunction.sample_cost: Monte Carlo samples, seeded (EUR/kW)
samples = uncertain.sample_cost(25.0, 10000, rng=1)
float(samples.mean()), float(samples.std())

# %% Uncertain form parameters: a normal distribution of the coefficient
with_parameters_uncertain = UncertainCostFunction(
    technology="test_boiler",
    source="synthetic A",
    technology_type=TechnologyType.BIOMASS_BOILER,
    size_unit="kW",
    investment_year=2025,
    size_min=10.0,
    size_max=100.0,
    form=PowerLaw(0.0, 1000.0, -0.5),
    parameter_uncertainty={
        "coefficient": Distribution(DistributionKind.NORMAL, mean=1000.0, std_dev=50.0)
    },
)
with_parameters_uncertain.sample_cost(25.0, 5000, rng=2).std()  # EUR/kW
