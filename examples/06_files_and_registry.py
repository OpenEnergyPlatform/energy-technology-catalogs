"""Cost function files and the registry.

Writes cost functions to CSV and JSON files in a temporary folder, reads them
back, and manages a ``CostFunctionRegistry``. All numbers are invented.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

# %% Imports
import tempfile
from pathlib import Path

from energy_technology_catalogs.costs import (
    Constant,
    CostFunction,
    CostFunctionRegistry,
    Linear,
    PiecewiseLinear,
    PowerLaw,
    TechnologyType,
    read_cost_functions,
    write_cost_functions,
)


# %% Three invented functions
heat_pump = CostFunction(
    technology="test_heat_pump",
    source="synthetic A",
    technology_type=TechnologyType.HEAT_PUMP,
    size_unit="kW",
    investment_year=2025,
    size_min=10.0,
    size_max=1000.0,
    form=PowerLaw(0.0, 3000.0, -0.25),  # EUR/kW
    fixed_om=PiecewiseLinear.from_points([10, 100, 1000], [40, 25, 15]),
    installation_included=True,
    installation_share=Constant(0.3),
    tax_rate=0.19,
)
boiler = CostFunction(
    technology="test_boiler",
    source="synthetic B",
    technology_type=TechnologyType.BIOMASS_BOILER,
    size_unit="kW",
    investment_year=2025,
    size_min=10.0,
    size_max=100.0,
    form=PowerLaw(0.0, 1000.0, -0.5),
)
tank = CostFunction(
    technology="test_tank",
    source="synthetic B",
    technology_type=TechnologyType.TTES,
    size_unit="m3",
    investment_year=2030,
    size_min=10.0,
    size_max=200.0,
    form=Linear(500.0, -0.5),
)
heat_pump.key, boiler.key, tank.key

# %% CostFunctionRegistry.add and extend: register functions
registry = CostFunctionRegistry()
registry.add(heat_pump)
registry.extend([boiler, tank])
len(registry)

# %% CostFunctionRegistry.get: look up by key or by a (technology, source, year) tuple
registry.get(heat_pump.key), registry.get(("test_boiler", "synthetic B", 2025))

# %% CostFunctionRegistry.filter: by technology, source, year or technology type
[f.name for f in registry.filter(source="synthetic B")]

# %% CostFunctionRegistry.filter by technology type
registry.filter(technology_type=TechnologyType.TTES)

# %% CostFunctionRegistry.replace: swap a registered function for a changed one
registry.replace(boiler.scaled(1.1))
replaced = registry.get(boiler.key)
assert replaced is not None  # get returns None for an unknown key
replaced.calculate_cost(50.0)  # EUR/kW

# %% CostFunctionRegistry.remove: returns the removed function
removed = registry.remove(tank.key)
removed.name, len(registry)

# %% write_cost_functions and read_cost_functions: CSV, XLSX or JSON by suffix
with tempfile.TemporaryDirectory() as folder:
    csv_path = Path(folder) / "functions.csv"
    json_path = Path(folder) / "functions.json"
    write_cost_functions(registry.filter(), csv_path)
    write_cost_functions(registry.filter(), json_path)
    from_csv = read_cost_functions(csv_path)
    from_json = read_cost_functions(json_path)
    first_line = csv_path.read_text(encoding="utf-8-sig").splitlines()[0]
[f.key for f in from_csv] == [f.key for f in from_json], first_line

# %% CostFunctionRegistry.save and load: write all functions, read them again
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "registry.json"
    registry.save(path)
    other = CostFunctionRegistry()
    n_loaded = other.load(path)
n_loaded, other.technologies(), other.sources(), other.investment_years()
