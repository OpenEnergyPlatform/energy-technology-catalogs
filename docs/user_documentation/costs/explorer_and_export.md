<!--
SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: CC-BY-4.0
-->

# Plots, explorer and Excel export

Cost functions can be looked at in four ways. All of them show the same
numbers, because all of them call the same functions of the package.

| Way | For whom | Needs |
|---|---|---|
| [Plot functions](#plot-functions) | Python users, in scripts and notebooks | `[viz]` |
| [Explorer](#explorer) | Python users, in the browser: compare, fit, calibrate, export | `[viz]` |
| [Static explorer page](#static-explorer-page) | Anyone with a browser | nothing |
| [Excel workbook](#excel-workbook) | Anyone with Excel or LibreOffice | nothing |

The plots and the explorer need the optional dependencies plotly and Dash:

```bash
pip install energy-technology-catalogs[viz]
```

Runnable scripts for everything on this page are in [Examples](examples.md).

## What is shown

- **Specific cost** in currency per size unit, **absolute cost** in
  currency, and the **fixed operation and maintenance cost** in currency per
  size unit and year, each over the size.
- Cost is net or gross (value-added tax), with or without planning and
  installation, as chosen. Fixed operation and maintenance cost has neither
  tax nor installation.
- Outside its size range a function keeps the specific cost of the range
  limit; that part of a curve is drawn faded. With extrapolation switched on
  the form is evaluated at the requested size instead.
- Prices are those of each function's price year, or of one target year for
  all functions. The adjustment multiplies the cost by the factor of a
  price index between the two years.
- The uncertainty band is the range between two quantiles (5 % and 95 % by
  default) of the output uncertainty of a function. Functions without
  uncertainty bounds have no band.
- Functions with different size units (kW, m², l) are never drawn on one
  axis: one unit is active, the other functions are listed in a note.
- Colour stands for the technology type, the line pattern tells the
  functions of one type apart.
- Every figure has a frame around the plot area. The cost axis title stands
  above the plot area, with the quantity and its unit on the first line and
  the notes (tax, installation, price year) below, so that it is readable in
  a low figure too. A logarithmic axis labels 1, 2 and 5 of each decade.
  Legend labels longer than 60 characters lose their middle (the full text
  is in the hover label), and a long legend scrolls instead of covering the
  plot.
- `PlotSettings(minor_grid=True)` adds minor gridlines.

## Plot functions

```python
from energy_technology_catalogs.costs.viz import (
    CurveSettings,
    PlotSettings,
    plot_cost_functions,
)
from energy_technology_catalogs.sources import load_cost_functions

registry = load_cost_functions(source="snapshot")
functions = [f for f in registry if f.size_unit == "kW"][:3]

figure = plot_cost_functions(
    functions,
    CurveSettings(include_tax=True, target_year=2025),
    PlotSettings(quantity="specific", log_x=True),
)
figure.show()
```

| Function | Result |
|---|---|
| `plot_cost_functions(functions, settings, plot)` | Investment cost over the size |
| `plot_fixed_om(functions, settings, plot)` | Fixed operation and maintenance cost over the size |
| `plot_fit(sizes, costs, result)` | Data points and the form fitted to them |
| `plot_price_index(indices)` | Price levels of one or several price indices |
| `CostFunction.plot(**settings)` | Plot of one function |
| `compute_curves(functions, settings)` | The curves as arrays, without a figure |
| `probe(functions, size, settings)` | Table of the cost of each function at one size |
| `curves_to_frame(curves)` | Curves as a long table, e.g. for a CSV file |
| `build_figure(curves, plot)` | Figure from curves that were computed before |

`plot_cost_functions`, `plot_fixed_om`, `compute_curves` and `probe` take
`origins=[...]` with one entry per function when the functions come from
several data origins (see [Comparing data origins](#comparing-data-origins)).

`CurveSettings` holds what is calculated (size range, installation, tax,
extrapolation, target price year and price index, uncertainty), `PlotSettings`
how it is drawn (quantity, axes, title, legend, curve styles). The figures are
plotly figures and can be changed further or saved with `figure.write_html()`
and `figure.write_image()`.

## Explorer

```bash
python -m energy_technology_catalogs.costs.viz.explorer --source snapshot
```

The command starts a local server and prints its address
(`http://127.0.0.1:8050`). `--source` selects the catalog data ticked at
the start: `auto` (the Open Energy Platform, the packaged snapshot if it
cannot be reached), `oep`, `snapshot` or `none`; `--port` and `--host`
change the address. The server
is meant for the own computer: it binds to `127.0.0.1` unless another host
is given.

Own cost functions are explored with `create_app`:

```python
from energy_technology_catalogs.costs.viz.explorer import create_app

app = create_app(registry)  # a CostFunctionRegistry
app.run()
```

The screen has a control pane on the left, the plot, and a details pane
below the plot.

| Tab | Content |
|---|---|
| Data | Catalog data to load; add functions from a CSV, XLSX or JSON file; table of the loaded data origins |
| Selection | Rows of technology, origin, source and year; all functions matching any row are plotted |
| Cost | Installation, tax, extrapolation, size range, logarithmic axes |
| Uncertainty | Bands, distribution, quantiles |
| Prices | Target price year, price index, a second index for comparison, preview of the price levels |
| Function details | Form, parameters, size range and the other data of the selected functions |
| Probe | Cost of every selected function at one size |
| Fit and calibrate | Fit a form to pasted data points; shift a selected function to a known point |
| Plot settings | Label, colour, line pattern and width per curve; minor gridlines; title and font |
| Export | CSV of the curves, Excel workbook, static HTML page, session file |

**Fit:** paste one size and one cost per line (separated by a semicolon, a
tab or spaces; decimal comma or point), choose the form and whether the costs
are specific or absolute, and select "Fit and add". The fitted function is
added to the selection with the source "fitted (session)"; the note beside
the buttons gives the parameters, the root mean square error and R².

**Calibrate:** choose one of the selected functions and a method; the
function is changed so that it passes through the first data point and is
added with the source "calibrated (session)".

Functions that are added, fitted or calibrated live in the browser session
only. "Save session" writes them, the selection, the ticked catalog data and
all settings to a JSON file; "Load session" restores them. Session files of
the previous format (version 1) are still read.

### Comparing data origins

An **origin** is where cost functions were loaded from: one reading of a
catalog (the Open Energy Platform or the packaged snapshot), an uploaded
file, or the functions fitted and calibrated in the session. The **source**
of a function remains the publication it names. The same function
(technology, source, investment year) can therefore be loaded from several
origins at once.

- On the "Data" tab, tick the catalog data to load. Each uploaded file
  becomes an origin of its own. The table below lists every origin with its
  number of functions and conversion notes; file and session origins can be
  removed there. An origin that could not be loaded is listed with the
  reason, the others stay usable.
- A selection row without an origin ("All origins") selects the matching
  functions of every origin: the curves of one function from two origins
  are drawn in the same colour with different line patterns, and the legend
  names the origin. Choose an origin in the row to see one of them.
- With two catalog origins loaded, a note on the "Data" tab counts the
  functions that are equal, different, or held by one origin only.
- The tables, the CSV file, the workbook and the static page carry the
  origin.

In Python the same is done with `CostFunctionCollection`:

```python
from energy_technology_catalogs.sources import load_collection

collection = load_collection(
    [("kww_technikkatalog", "oep"), ("kww_technikkatalog", "snapshot")]
)
comparison = collection.compare(
    "kww_technikkatalog:oep", "kww_technikkatalog:snapshot"
)
print(comparison.summary())
```

A further catalog becomes available here as soon as the package has an
adapter for it.

### Resizing the panes

The border between the settings and the plot and the border between the plot
and the tables can be moved: drag the border, or focus it with the Tab key
and use the arrow keys (Home and End jump to the limits). A double click or
Escape restores the default. The settings pane is 280 to 560 px wide (at
most 45 % of the window), the table pane 160 to 520 px high (at most 60 %
of the window). The sizes are not stored: reloading the page restores the
defaults. Below a window width of 720 px the panes are stacked and cannot
be resized.

## Static explorer page

A static explorer of the catalog functions is part of this documentation:
<a href="../../../explorer/index.html">open the static explorer</a>.
It is one HTML file
without a server. It offers the selection, the three quantities,
installation, tax, target price year, bands, logarithmic axes, minor
gridlines and the cost at one size; with functions from several data origins
(`origins=[...]`) it also offers a choice of the origin. It cannot extrapolate, fit or calibrate, and the cost at a size is
interpolated between the calculated points of a curve (labelled
"interpolated" on the page).

The same page is written for any functions with

```python
from energy_technology_catalogs.costs.viz import write_static_explorer

write_static_explorer(functions, "explorer.html", include_plotlyjs=True)
```

With `include_plotlyjs=True` the file contains plotly.js (about 5 MB) and
works offline; `"cdn"` gives a small file that loads plotly.js from the
internet.

## Excel workbook

```python
from energy_technology_catalogs.costs.export import export_workbook

export_workbook(functions, "cost_functions.xlsx", target_year=2025)
```

The workbook of the catalog functions can be downloaded here:
<a href="../../../explorer/cost_functions.xlsx">cost_functions.xlsx</a>.
Both files are generated when the documentation is built, so the links are
plain HTML links relative to this page.

The workbook calculates with cell formulas, so it stays usable without
Python: change an input and the results follow.

| Sheet | Content |
|---|---|
| `README` | Purpose, formulas, calculation order, attribution and licence |
| `Inputs` | Target price year, installation, tax, extrapolation, quantiles; the functions shown in the chart |
| `Parameters` | One row per function: identity, size range, form parameters, uncertainty. The cells `size_from`, `size_to` and `probe_size` are meant to be edited |
| `Tables` | Support points of tabulated (piecewise linear) forms |
| `PriceIndex` | Rates and price levels by year |
| `Evaluation` | Cost, band and fixed operation and maintenance cost on a size grid per function and at its probe size |
| `ChartData`, `Chart` | Curves of the functions chosen on `Inputs` |

The calculation order of the formulas is the one of the package: limit the
size to the size range (unless extrapolation is on), evaluate the form, add
or remove installation, apply the uncertainty quantile, remove tax, convert
between specific and absolute cost, multiply by the price factor. A size of
zero or less, a size range with `size_from` above `size_to` or a quantile
outside 0 to 1 gives `#N/A` instead of a number.

Bands that cannot be written as a closed formula (functions with parameter
uncertainty or a log-normal distribution) are written as numbers; the
`README` sheet lists these functions. Their bands do not follow a change of
the quantiles on `Inputs`.

## Licence and attribution of exported data

Exports of catalog data (CSV, workbook, static page) contain the data of
the catalog and fall under its licence, see
[Data sources](data_sources.md#licence-and-attribution). The workbook and
the static page carry the attribution text; keep it when passing the files
on. `catalog_attribution()` returns the text for own exports.
