"""Cost functions and function forms.

Builds a cost function from a function form, evaluates it with the options of
``calculate_cost`` and ``calculate_fixed_om``, and shows the seven function
forms and the helpers that create or change them. All numbers are invented.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

# %% Imports
import numpy as np

from energy_technology_catalogs.costs import (
    Constant,
    CostBasis,
    CostForm,
    CostFunction,
    CostFunctionKey,
    Exponential,
    Linear,
    Logarithmic,
    PiecewiseLinear,
    Polynomial,
    PowerLaw,
    TechnologyType,
    form_from_dict,
    form_from_parameters,
)


# %% PowerLaw: offset + coefficient * size^exponent (EUR/kW for a specific basis)
form = PowerLaw(offset=0.0, coefficient=3000.0, exponent=-0.25)
form.evaluate(100.0)  # EUR/kW at 100 kW

# %% The other forms: Linear, Polynomial, Logarithmic, Exponential, Constant
forms: list[CostForm] = [
    Linear(offset=500.0, slope=-0.2),
    Polynomial((900.0, -1.5, 0.001)),  # c0 + c1 * x + c2 * x^2
    Logarithmic(offset=1500.0, coefficient=-150.0),
    Exponential(offset=300.0, coefficient=900.0, rate=-0.004),
    Constant(450.0),
]
[round(float(f.evaluate(100.0)), 2) for f in forms]  # EUR/kW at 100 kW

# %% PiecewiseLinear.from_points: tabulated form, points in any order
table = PiecewiseLinear.from_points([1000.0, 10.0, 100.0], [15.0, 40.0, 25.0])
table.sizes, table.parameters()  # support sizes in kW and values v0, v1, v2

# %% CostForm.parameters and with_parameters: read and replace parameters
form.parameters()  # {'offset': 0.0, 'coefficient': 3000.0, 'exponent': -0.25}
form.with_parameters(coefficient=2800.0)

# %% CostForm.scaled: a form whose output is a multiple of the original
form.scaled(1.1)

# %% form_from_parameters and form_from_dict: rebuild forms from plain data
rebuilt = form_from_parameters("power_law", form.parameters())
restored = form_from_dict(form.to_dict())
rebuilt == restored == form

# %% CostFunction: heat pump, specific basis, 10 to 1000 kW
heat_pump = CostFunction(
    technology="test_heat_pump",
    source="synthetic A",
    technology_type=TechnologyType.HEAT_PUMP,
    size_unit="kW",
    investment_year=2025,
    size_min=10.0,
    size_max=1000.0,
    form=PowerLaw(0.0, 3000.0, -0.25),  # EUR/kW, gross
    cost_basis=CostBasis.SPECIFIC,
    fixed_om=PiecewiseLinear.from_points([10, 100, 1000], [40, 25, 15]),  # EUR/(kW a)
    installation_included=True,
    installation_share=Constant(0.3),
    tax_rate=0.19,
    uncertainty_lower=-0.2,
    uncertainty_upper=0.2,
    price_year=2020,
)
heat_pump.name, heat_pump.key

# %% CostFunctionKey: identity of a function (technology, source, year)
key = CostFunctionKey("test_heat_pump", "synthetic A", 2025)
key == heat_pump.key

# %% TechnologyType: category with labels and ontology IRI
TechnologyType.HEAT_PUMP.label("en"), TechnologyType.HEAT_PUMP.label("de")

# %% CostFunction.calculate_cost: net, specific, EUR/kW, with installation
heat_pump.calculate_cost(100.0)

# %% calculate_cost options: gross, without installation, absolute EUR
(
    heat_pump.calculate_cost(100.0, include_tax=True),
    heat_pump.calculate_cost(100.0, include_installation=False),
    heat_pump.calculate_cost(100.0, specific=False),
)

# %% calculate_cost on an array of sizes (kW)
heat_pump.calculate_cost(np.array([10.0, 50.0, 200.0, 1000.0]))

# %% calculate_cost outside the range: clamped with a warning, or extrapolated
heat_pump.calculate_cost(2000.0, extrapolate=True)  # EUR/kW at 2000 kW

# %% CostFunction.calculate_fixed_om: fixed O&M per year
(
    heat_pump.calculate_fixed_om(100.0),  # EUR/(kW a)
    heat_pump.calculate_fixed_om(100.0, specific=False),  # EUR/a
)

# %% CostFunction.scaled: all cost parameters times a factor
heat_pump.scaled(1.1).calculate_cost(100.0)

# %% CostFunction.with_form: same function with another investment cost form
heat_pump.with_form(Linear(1500.0, -0.5)).calculate_cost(100.0)

# %% CostFunction.to_dict and from_dict: plain data and back
data = heat_pump.to_dict()
CostFunction.from_dict(data) == heat_pump
