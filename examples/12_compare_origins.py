"""Cost functions from several data origins side by side.

An origin is where cost functions were loaded from: one reading of a
catalog, a file or the functions of a session. The source of a function
stays the publication it names. A collection keeps one registry per origin,
so the same function (technology, source, investment year) can be held
twice, e.g. from the Open Energy Platform and from the packaged snapshot,
and be compared, plotted and exported with its origin. All numbers of the
functions built here are invented.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

# %% Imports
import dataclasses
import tempfile
from pathlib import Path

from energy_technology_catalogs.costs import (
    CostFunction,
    CostFunctionCollection,
    FunctionRef,
    OriginComparison,
    OriginInfo,
    PowerLaw,
    TechnologyType,
)
from energy_technology_catalogs.costs.export import export_workbook
from energy_technology_catalogs.costs.viz import (
    PlotSettings,
    plot_cost_functions,
    style_sequence,
)
from energy_technology_catalogs.sources import CatalogSpec, load_collection


# %% One function as two origins hold it: the second reading was revised
heat_pump = CostFunction(
    technology="Heat pump, air",
    source="Example study A",
    technology_type=TechnologyType.HEAT_PUMP,
    size_unit="kW",
    investment_year=2025,
    size_min=10.0,
    size_max=1000.0,
    form=PowerLaw(0.0, 3000.0, -0.25),  # EUR/kW
    price_year=2022,
)
revised = dataclasses.replace(heat_pump, form=PowerLaw(0.0, 3300.0, -0.25))
boiler = dataclasses.replace(
    heat_pump,
    technology="Gas boiler",
    technology_type=TechnologyType.GAS_BOILER,
    form=PowerLaw(0.0, 900.0, -0.3),
)
heat_pump.key == revised.key  # same identity, different coefficient

# %% CostFunctionCollection: one registry per origin, described by OriginInfo
collection = CostFunctionCollection()
collection.add_origin(
    OriginInfo("first", "First reading", kind="file"), [heat_pump, boiler]
)
collection.add_origin(OriginInfo("second", "Second reading", kind="file"), [revised])
[(info.label, len(collection.registry(info.name))) for info in collection.origins()]

# %% FunctionRef: origin and key identify a function in the collection
ref = FunctionRef("second", heat_pump.key)
collection.get(ref) == revised  # True: the function of the second reading

# %% find: every origin that holds a key
[found.origin for found in collection.find(heat_pump.key)]

# %% compare: which keys two origins share and whether the functions are equal
comparison: OriginComparison = collection.compare("first", "second")
comparison.summary()

# %%
comparison.different, comparison.only_first

# %% Plot both readings of the heat pump; the legend names the origin
pairs = [(r, f) for r, f in collection.items() if r.key == heat_pump.key]
functions = [function for _, function in pairs]
origins = [found.origin for found, _ in pairs]
labels = {info.name: info.label for info in collection.origins()}
figure = plot_cost_functions(
    functions,
    plot=PlotSettings(
        legend_fields=("technology", "origin"),
        origin_labels=labels,
        minor_grid=True,
    ),
    origins=origins,
)
[trace.name for trace in figure.data]
# figure.show()

# %% style_sequence: the default colour and line pattern by position; functions
# with the same key share the colour of their type and differ in the pattern
style_sequence(functions)

# %% Workbook with a column for the origin and unique function names
folder = tempfile.TemporaryDirectory()
workbook = export_workbook(
    functions,
    Path(folder.name) / "two_readings.xlsx",
    origins=[labels[origin] for origin in origins],
)
workbook.name

# %% load_collection: catalog readings as origins; CatalogSpec names a reading.
# The packaged snapshot needs no network; add CatalogSpec(source="oep") to load
# the Open Energy Platform next to it and compare the two with compare().
loaded = load_collection([CatalogSpec(source="snapshot")])
[(info.name, info.label, info.failed) for info in loaded.origins()]

# %% A reading that cannot be loaded is kept as a failed origin with its reason
# (OriginInfo.failed, OriginInfo.message); the other origins stay usable.
len(loaded) > 0

# %% Clean up the temporary folder
folder.cleanup()
