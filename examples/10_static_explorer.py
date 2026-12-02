"""Static explorer page for readers without Python.

Writes cost functions into one HTML file that opens in any browser: the
reader chooses functions, switches between specific cost, absolute cost and
fixed operation and maintenance cost, toggles installation, tax and the
price year and reads the cost at a size. The page computes nothing new; it
shows curves that the package has calculated. All numbers are invented.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

# %% Imports
import tempfile
from pathlib import Path

from energy_technology_catalogs.costs import (
    Constant,
    CostFunction,
    PiecewiseLinear,
    PowerLaw,
    PriceIndex,
    TechnologyType,
)
from energy_technology_catalogs.costs.export import export_workbook
from energy_technology_catalogs.costs.viz import (
    CurveSettings,
    static_payload,
    write_static_explorer,
)


# %% Two invented functions
heat_pump = CostFunction(
    technology="Heat pump, air",
    source="Example study A",
    technology_type=TechnologyType.HEAT_PUMP,
    size_unit="kW",
    investment_year=2025,
    size_min=10.0,
    size_max=1000.0,
    form=PowerLaw(0.0, 3000.0, -0.25),  # EUR/kW, gross
    fixed_om=PiecewiseLinear.from_points([10, 100, 1000], [40, 25, 15]),  # EUR/(kW a)
    installation_included=True,
    installation_share=Constant(0.3),
    tax_rate=0.19,
    uncertainty_lower=-0.2,
    uncertainty_upper=0.2,
    price_year=2022,
)
boiler = CostFunction(
    technology="Gas boiler",
    source="Example study A",
    technology_type=TechnologyType.GAS_BOILER,
    size_unit="kW",
    investment_year=2025,
    size_min=10.0,
    size_max=1000.0,
    form=PiecewiseLinear.from_points([10, 100, 1000], [400, 180, 90]),  # EUR/kW
    price_year=2024,
)
index = PriceIndex({2022: 0.10, 2023: 0.01, 2024: 0.02, 2025: 0.02})
attribution = {
    "title": "Example study A",
    "license": "CC-BY-4.0",
    "attribution": "Data: Example study A (invented)",
    "url": "https://example.org",
}

# %% write_static_explorer: one file, plotly.js loaded from the CDN
folder = tempfile.TemporaryDirectory()
settings = CurveSettings(target_year=2025, price_index=index)
page = write_static_explorer(
    [heat_pump, boiler],
    Path(folder.name) / "explorer.html",
    settings=settings,
    title="Cost functions of example study A",
    include_plotlyjs="cdn",  # True embeds plotly.js: about 5 MB, works offline
    workbook_href="cost_functions.xlsx",
    attribution=attribution,
)
page.stat().st_size // 1024  # size in kB

# %% The workbook the page links to, next to the page
workbook = export_workbook(
    [heat_pump, boiler],
    Path(folder.name) / "cost_functions.xlsx",
    target_year=2025,
    price_index=index,
)
workbook.name

# %% static_payload: the data inside the page, e.g. for an own page
payload = static_payload([heat_pump, boiler], settings, attribution=attribution)
sorted(payload)

# %% One entry per function: identity, curves in EUR/kW, band multipliers
entry = payload["functions"][0]
entry["label"], entry["band"], len(entry["sizes"])

# %% Clean up the temporary folder
folder.cleanup()
