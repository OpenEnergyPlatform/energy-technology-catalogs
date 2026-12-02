"""Plots of cost functions.

Calculates cost curves as plain arrays and draws them with plotly: specific
and absolute investment cost, fixed operation and maintenance cost,
uncertainty bands, price adjustment, a probe size and a fitted form. Needs
the optional dependencies: ``pip install energy-technology-catalogs[viz]``.
All numbers are invented.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

# %% Imports
from energy_technology_catalogs.costs import (
    Constant,
    CostBasis,
    CostFunction,
    PiecewiseLinear,
    PowerLaw,
    PriceIndex,
    TechnologyType,
    fit_cost_form,
)
from energy_technology_catalogs.costs.viz import (
    Curve,
    CurveSettings,
    PlotSettings,
    assign_styles,
    build_figure,
    compute_curves,
    currency_label,
    curves_to_frame,
    plot_cost_functions,
    plot_fit,
    plot_fixed_om,
    plot_price_index,
    probe,
)


# %% Two heat pumps and a storage, invented: specific EUR/kW, absolute EUR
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
    price_year=2020,
)
heat_pump_b = CostFunction(
    technology="Heat pump, air",
    source="Example study B",
    technology_type=TechnologyType.HEAT_PUMP,
    size_unit="kW",
    investment_year=2025,
    size_min=20.0,
    size_max=500.0,
    form=PowerLaw(0.0, 5000.0, 0.8),  # EUR for the whole unit
    cost_basis=CostBasis.ABSOLUTE,
    price_year=2023,
)
storage = CostFunction(
    technology="Heat storage",
    source="Example study A",
    technology_type=TechnologyType.THERMAL_STORAGE,
    size_unit="m3",
    investment_year=2025,
    size_min=1.0,
    size_max=100.0,
    form=PowerLaw(0.0, 1500.0, -0.4),  # EUR/m3
)
functions = [heat_pump, heat_pump_b, storage]

# %% CostFunction.plot: one function, specific cost in EUR/kW over the size
heat_pump.plot()

# %% CostFunction.plot with settings: absolute cost in EUR, gross, 2025 prices
heat_pump.plot(quantity="absolute", include_tax=True, target_year=2025)

# %% plot_cost_functions: several functions; the m3 function is left out
plot_cost_functions(functions)

# %% CurveSettings: one price year, no installation, a wider size axis
index = PriceIndex({2021: 0.03, 2022: 0.10, 2023: 0.01, 2024: 0.02, 2025: 0.02})
settings = CurveSettings(
    target_year=2025,
    price_index=index,
    include_installation=False,
    size_min=5.0,  # kW; outside a function's range the limit value is used
    size_max=2000.0,
)
plot_cost_functions(functions, settings)

# %% PlotSettings: linear axes, shorter legend, own colour for one curve
plot = PlotSettings(
    log_x=False,
    legend_fields=("source",),
    title="Air heat pumps, invented numbers",
    styles={heat_pump.key: {"color": "#000000", "width": 3}},
)
plot_cost_functions(functions, settings, plot)

# %% plot_fixed_om: fixed operation and maintenance cost in EUR/(kW a)
plot_fixed_om(functions, settings)

# %% compute_curves: the arrays behind the figures, and notes on what is left out
curves, notes = compute_curves(functions, settings)
notes

# %% Curve: sizes in kW, specific cost in EUR/kW, absolute cost in EUR, band
curve: Curve = curves[0]
curve.sizes[:3], curve.specific[:3], curve.absolute[:3], curve.price_factor

# %% build_figure: draw curves that are already calculated, with a probe line
build_figure(curves, PlotSettings(probe_size=250.0))

# %% probe: the cost of every function at one size (here 250 kW)
probe([heat_pump, heat_pump_b], 250.0, settings)

# %% curves_to_frame: long table of the curves, e.g. for a CSV file
curves_to_frame(curves).head()

# %% assign_styles: colour by technology type, dash pattern within a type
assign_styles(functions)

# %% plot_price_index: compare price indices; lines mark price and target year
constant = PriceIndex({year: 0.02 for year in range(2021, 2026)})
plot_price_index(
    {"Example index": index, "2 % per year": constant},
    base_year=2020,
    mark_years=[2020, 2023, 2025],
)

# %% currency_label: the symbol used in axis titles
currency_label("EUR")

# %% plot_fit: data points (kW, EUR/kW) and the form fitted to them
sizes = [10.0, 30.0, 100.0, 300.0, 1000.0]
costs = [1700.0, 1270.0, 960.0, 715.0, 540.0]
result = fit_cost_form(sizes, costs, "power_law")
plot_fit(sizes, costs, result, size_unit="kW", cost_unit="EUR/kW")

# %% Save a figure as a file that opens in any browser
import tempfile
from pathlib import Path


with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "heat_pumps.html"
    plot_cost_functions(functions, settings).write_html(path, include_plotlyjs="cdn")
    size_kB = path.stat().st_size // 1024
size_kB
