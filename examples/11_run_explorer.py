"""Interactive explorer in the browser.

Builds the explorer app for own cost functions. Run the file as a script
(``python examples/11_run_explorer.py``) to start the server and open
http://127.0.0.1:8050; the cells alone only build the app. The explorer with
the catalog data starts without a script:
``python -m energy_technology_catalogs.costs.viz.explorer --source snapshot``.
All numbers are invented.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

# %% Imports
from energy_technology_catalogs.costs import (
    CostFunction,
    CostFunctionRegistry,
    PiecewiseLinear,
    PowerLaw,
    TechnologyType,
)
from energy_technology_catalogs.costs.viz.explorer import create_app


# %% A registry with two invented functions
registry = CostFunctionRegistry()
registry.add(
    CostFunction(
        technology="Heat pump, air",
        source="Example study A",
        technology_type=TechnologyType.HEAT_PUMP,
        size_unit="kW",
        investment_year=2025,
        size_min=10.0,
        size_max=1000.0,
        form=PowerLaw(0.0, 3000.0, -0.25),  # EUR/kW
        fixed_om=PiecewiseLinear.from_points([10, 100, 1000], [40, 25, 15]),
        uncertainty_lower=-0.2,
        uncertainty_upper=0.2,
    )
)
registry.add(
    CostFunction(
        technology="Gas boiler",
        source="Example study A",
        technology_type=TechnologyType.GAS_BOILER,
        size_unit="kW",
        investment_year=2025,
        size_min=10.0,
        size_max=1000.0,
        form=PiecewiseLinear.from_points([10, 100, 1000], [400, 180, 90]),  # EUR/kW
    )
)
len(registry)

# %% create_app: the explorer for these functions (nothing is started yet)
app = create_app(registry)
app.title

# %% create_app without functions: the catalog, here from the packaged snapshot
catalog_app = create_app(source="snapshot")
catalog_app.title

# %% Start the server when the file is run as a script; stop it with Ctrl+C
if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8050)
