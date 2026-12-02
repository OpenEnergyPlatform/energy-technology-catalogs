"""Fitting function forms and calibrating cost functions.

Fits forms to invented data points with ``fit_cost_form``, wraps the result in
a cost function, and adjusts an existing function to observed costs with
``calibrate_cost_function`` and ``calibrate_to_point``.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

# %% Imports
import numpy as np

from energy_technology_catalogs.costs import (
    CostBasis,
    CostFunction,
    FitResult,
    PowerLaw,
    TechnologyType,
    calibrate_cost_function,
    calibrate_to_point,
    fit_cost_form,
)


# %% Invented data: specific cost in EUR/kW of a power law with small noise
sizes = np.array([10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0])  # kW
noise = np.array([1.02, 0.98, 1.01, 0.99, 1.02, 0.98, 1.01])
costs = 3000.0 * sizes**-0.25 * noise  # EUR/kW
costs.round(1)

# %% fit_cost_form: power law, specific basis
result: FitResult = fit_cost_form(sizes, costs, "power_law")
result.form, result.r_squared

# %% FitResult: residuals, rmse, number of points, solver success
result.rmse, result.n_points, result.success, result.message

# %% fit_cost_form: linear, polynomial (degree), and a fixed parameter
linear = fit_cost_form(sizes, costs, "linear")
quadratic = fit_cost_form(sizes, costs, "polynomial", degree=2)
no_offset = fit_cost_form(sizes, costs, "power_law", fixed={"offset": 0.0})
linear.r_squared, quadratic.r_squared, no_offset.form

# %% fit_cost_form: piecewise linear through nodes, values are fitted
nodes = fit_cost_form(sizes, costs, "piecewise_linear", nodes=[10.0, 100.0, 1000.0])
nodes.form.parameters()  # EUR/kW at the nodes

# %% A cost function from the fitted form
fitted = CostFunction(
    technology="test_heat_pump",
    source="synthetic fit",
    technology_type=TechnologyType.HEAT_PUMP,
    size_unit="kW",
    investment_year=2025,
    size_min=10.0,
    size_max=1000.0,
    form=result.form,
    cost_basis=CostBasis.SPECIFIC,
)
fitted.calculate_cost(100.0)  # EUR/kW

# %% calibrate_cost_function: adjust a function to observed (size, cost) points
original = CostFunction(
    technology="test_heat_pump",
    source="synthetic A",
    technology_type=TechnologyType.HEAT_PUMP,
    size_unit="kW",
    investment_year=2025,
    size_min=10.0,
    size_max=1000.0,
    form=PowerLaw(0.0, 3000.0, -0.25),
)
observations = [(20.0, 1500.0), (100.0, 1050.0), (500.0, 700.0)]  # kW, EUR/kW
calibrated = calibrate_cost_function(original, observations)
original.calculate_cost(100.0), calibrated.calculate_cost(100.0)  # EUR/kW

# %% calibrate_cost_function with proportional=True: one scaling factor
scaled = calibrate_cost_function(original, observations, proportional=True)
scaled.form.parameters()

# %% calibrate_to_point: pass through one point, three methods
(
    calibrate_to_point(original, (100.0, 1100.0), "proportional").calculate_cost(100.0),
    calibrate_to_point(original, (100.0, 1100.0), "vertical_shift").calculate_cost(
        100.0
    ),
    calibrate_to_point(original, (100.0, 1100.0), "coefficient").calculate_cost(100.0),
)
