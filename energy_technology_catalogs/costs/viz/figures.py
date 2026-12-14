"""Plotly figures of cost functions.

The figures are built from curves (see ``curves``) and show one quantity on
one axis: the specific investment cost, the absolute investment cost or the
fixed operation and maintenance cost. Values outside the size range of a
function are drawn faded, uncertainty bands as filled areas and the support
points of piecewise linear forms as markers.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT

Ported from the Uni Kassel cost function module v3.0.0; the second cost
axis of the original is replaced by a choice of the quantity.
"""

from __future__ import annotations

import textwrap
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import plotly.graph_objects as go

from energy_technology_catalogs.costs.collection import FunctionRef
from energy_technology_catalogs.costs.core import (
    CostFunction,
    CostFunctionKey,
    currency_label,
)
from energy_technology_catalogs.costs.fitting import FitResult
from energy_technology_catalogs.costs.inflation import PriceIndex
from energy_technology_catalogs.costs.viz.colors import (
    CATEGORICAL,
    rgba,
    style_sequence,
)
from energy_technology_catalogs.costs.viz.curves import (
    Curve,
    CurveSettings,
    compute_curves,
)


FONT_FAMILY = (
    'system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", "Noto Sans", '
    '"Liberation Sans", Arial, sans-serif'
)
"""System font stack of the Open Energy Platform style guide."""

TEXT_COLOR = "#294456"
"""Text colour of the Open Energy Platform style guide."""

QUANTITIES = ("specific", "absolute", "fixed_om")
_OUT_OF_RANGE_OPACITY = 0.4

AXIS_FRAME: dict[str, Any] = {
    "showline": True,
    "mirror": True,
    "linecolor": "#d7e2ea",
    "linewidth": 1,
    "ticks": "outside",
    "ticklen": 4,
    "tickcolor": "#d7e2ea",
    "automargin": True,
}
"""Axis settings of every data figure: a line on all four sides of the plot
area, short tick marks and room for the tick labels."""

LOG_TICKS = 5
"""Tick number plotly aims at on a logarithmic axis: it labels the powers of
ten, plus 2 and 5 while fewer than about four decades are shown, and every
digit only after zooming into less than about one and a half decades. With
plotly's own choice the digits 2 to 9 of every decade collide in a narrow
figure. A linear axis keeps plotly's choice, which follows the figure size."""

MINOR_GRID: dict[str, Any] = {"showgrid": True, "gridcolor": "#f1f5f8"}
"""Minor gridlines, lighter than the major ones (``PlotSettings.minor_grid``)."""

TITLE_LINE_CHARS = 60
"""Longest line of the notes below the cost axis title, in characters."""

COST_TITLE_NAME = "cost-title"
"""Name of the annotation that holds the cost axis title."""

LEGEND_LABEL_CHARS = 60
"""Longest legend label, in characters; a longer one loses its middle, the
hover label keeps the full text."""

LEGEND_MAX_HEIGHT = 0.25
"""Largest share of the figure height the legend takes before it scrolls
(``legend.maxheight``, which needs plotly 6.3)."""


@dataclass(frozen=True)
class PlotSettings:
    """Appearance of a cost function figure.

    :param quantity: ``"specific"`` (cost per size unit), ``"absolute"``
        (cost of a unit of that size) or ``"fixed_om"`` (fixed operation and
        maintenance cost per size unit and year).
    :param log_x: Logarithmic size axis.
    :param log_y: Logarithmic cost axis.
    :param title: Figure title.
    :param legend_fields: Fields of the function identity in legend labels:
        ``"technology"``, ``"source"``, ``"investment_year"`` and
        ``"origin"`` (the data origin of the curve).
    :param origin_labels: Display text by origin name for the legend; an
        origin without entry is shown by its name.
    :param minor_grid: Draw minor gridlines on both axes.
    :param band_opacity: Opacity of the uncertainty bands, 0 to 1.
    :param mark_range_limits: Draw values outside the size range of a
        function faded; if False they are drawn like the rest.
    :param probe_size: Size at which a vertical line is drawn.
    :param template: Plotly template name.
    :param font_size: Base font size in px.
    :param styles: Style overrides with the entries ``color``, ``dash``,
        ``width``, ``label`` and ``hidden``, by function key (applies to
        every origin of the key) or by ``FunctionRef`` (one origin; wins
        over an entry by key).
    """

    quantity: str = "specific"
    log_x: bool = True
    log_y: bool = False
    title: str | None = None
    legend_fields: tuple[str, ...] = ("technology", "source", "investment_year")
    band_opacity: float = 0.18
    mark_range_limits: bool = True
    probe_size: float | None = None
    template: str = "plotly_white"
    font_size: int = 13
    styles: Mapping[FunctionRef | CostFunctionKey, Mapping[str, Any]] | None = None
    origin_labels: Mapping[str, str] | None = None
    minor_grid: bool = False

    def __post_init__(self) -> None:
        if self.quantity not in QUANTITIES:
            raise ValueError(
                f"quantity must be one of {QUANTITIES}, got '{self.quantity}'."
            )


LEGEND_BELOW = {
    "orientation": "h",
    "yref": "container",
    "yanchor": "bottom",
    "y": 0,
    "x": 0,
    "xanchor": "left",
}
"""Legend at the lower edge of the figure; with a position relative to the
plot area it would cover the axis title in a low figure."""


def legend_below() -> dict[str, Any]:
    """Legend settings: :data:`LEGEND_BELOW` with a limited height.

    :return: Layout values for ``legend``.
    """
    return {**LEGEND_BELOW, "maxheight": LEGEND_MAX_HEIGHT}


def axis_layout(
    title: str, *, log: bool = False, minor_grid: bool = False, **more: Any
) -> dict[str, Any]:
    """Layout values of a framed axis.

    :param title: Axis title (plotly markup, ``<br>`` for a new line).
    :param log: Logarithmic axis.
    :param minor_grid: Draw minor gridlines.
    :param more: Further axis attributes; they win over the defaults.
    :return: Values for ``layout.xaxis`` or ``layout.yaxis``.
    """
    axis: dict[str, Any] = {
        **AXIS_FRAME,
        "title": {"text": title, "standoff": 8},
        "type": "log" if log else "linear",
    }
    if log:
        axis["nticks"] = LOG_TICKS
    if minor_grid:
        axis["minor"] = dict(MINOR_GRID)
    axis.update(more)
    return axis


def _wrap(text: str) -> str:
    """Text broken into lines of at most :data:`TITLE_LINE_CHARS` characters."""
    return "<br>".join(textwrap.wrap(text, TITLE_LINE_CHARS)) or text


def _short(label: str) -> str:
    """Label cut to :data:`LEGEND_LABEL_CHARS` characters.

    The middle is left out: labels of one figure often differ only at their
    end (year, data origin).
    """
    if len(label) <= LEGEND_LABEL_CHARS:
        return label
    tail = LEGEND_LABEL_CHARS // 3
    head = LEGEND_LABEL_CHARS - tail - 1
    return f"{label[:head]}…{label[-tail:]}"


def _legend_label(curve: Curve, plot: PlotSettings) -> str:
    """Legend label of a curve from fields of its key and its origin."""
    labels = plot.origin_labels or {}
    parts = [
        labels.get(curve.origin, curve.origin)
        if field == "origin"
        else str(getattr(curve.key, field))
        for field in plot.legend_fields
    ]
    return " | ".join(part for part in parts if part)


def _group(curve: Curve) -> str:
    """Identifier of the traces of a curve (legend group and trace meta)."""
    return f"{curve.origin} | {curve.key}" if curve.origin else str(curve.key)


def _values(
    curve: Curve, quantity: str
) -> tuple[np.ndarray | None, tuple[np.ndarray, np.ndarray] | None, np.ndarray | None]:
    """Values, band and support sizes of a curve for a quantity."""
    if quantity == "fixed_om":
        return curve.fixed_om_specific, None, curve.fixed_om_support_sizes
    if quantity == "absolute":
        band = curve.band_specific
        if band is not None:
            band = (band[0] * curve.sizes, band[1] * curve.sizes)
        return curve.absolute, band, curve.support_sizes
    return curve.specific, curve.band_specific, curve.support_sizes


def _common(values: Iterable[Any]) -> Any:
    """The value shared by all entries, or None if they differ or are missing."""
    unique = set(values)
    return unique.pop() if len(unique) == 1 else None


def _axis_titles(curves: Sequence[Curve], quantity: str) -> tuple[str, str]:
    """Titles of the size and the cost axis with units and price basis.

    The cost title has the quantity and its unit on the first line and the
    notes on the following ones (``<br>``).
    """
    unit = _common(curve.size_unit for curve in curves) or "size unit"
    currency = currency_label(
        _common(curve.function.currency for curve in curves) or "currency"
    )
    year = _common(curve.price_year for curve in curves)
    prices = f"{year} prices" if year is not None else "price year of each function"
    if quantity == "fixed_om":
        return (
            f"Size in {unit}",
            f"Fixed O&M cost in {currency}/({unit}·a)<br>" + _wrap(f"({prices})"),
        )
    tax = _common(curve.include_tax for curve in curves)
    installation = _common(curve.include_installation for curve in curves)
    notes = [
        "incl. VAT where a rate is stored"
        if tax is None
        else ("incl. VAT" if tax else "net"),
        "with installation" if installation else "without installation",
        prices,
    ]
    name, cost_unit = (
        ("Specific investment cost", f"{currency}/{unit}")
        if quantity == "specific"
        else ("Investment cost", currency)
    )
    return (
        f"Size in {unit}",
        f"{name} in {cost_unit}<br>" + _wrap(f"({', '.join(notes)})"),
    )


def _add_curve(
    figure: go.Figure, curve: Curve, plot: PlotSettings, style: Mapping[str, Any]
) -> None:
    """Add the traces of one curve to a figure."""
    values, band, support = _values(curve, plot.quantity)
    if values is None:
        return
    label = str(style.get("label") or _legend_label(curve, plot))
    color = str(style["color"])
    line = {
        "color": color,
        "dash": style["dash"],
        "width": float(style.get("width", 2)),
    }
    group = _group(curve)
    hover = f"{label}<br>%{{x:.4g}} {curve.size_unit}: %{{y:,.4g}}<extra></extra>"
    if band is not None:
        figure.add_trace(
            go.Scatter(
                x=curve.sizes,
                y=band[0],
                mode="lines",
                line={"width": 0},
                legendgroup=group,
                showlegend=False,
                hoverinfo="skip",
                meta={"role": "band_low", "key": group},
            )
        )
        figure.add_trace(
            go.Scatter(
                x=curve.sizes,
                y=band[1],
                mode="lines",
                line={"width": 0},
                fill="tonexty",
                fillcolor=rgba(color, plot.band_opacity),
                legendgroup=group,
                showlegend=False,
                hoverinfo="skip",
                meta={"role": "band_high", "key": group},
            )
        )
    inside = curve.in_range if plot.mark_range_limits else np.ones_like(curve.in_range)
    figure.add_trace(
        go.Scatter(
            x=curve.sizes,
            y=np.where(inside, values, np.nan),
            mode="lines",
            line=line,
            name=_short(label),
            legendgroup=group,
            hovertemplate=hover,
            meta={"role": "curve", "key": group},
        )
    )
    if not inside.all():
        # keep the neighbours of the range so the faded part joins the curve
        outside = ~inside
        joined = outside.copy()
        joined[1:] |= outside[:-1]
        joined[:-1] |= outside[1:]
        figure.add_trace(
            go.Scatter(
                x=curve.sizes,
                y=np.where(joined, values, np.nan),
                mode="lines",
                line=line,
                opacity=_OUT_OF_RANGE_OPACITY,
                legendgroup=group,
                showlegend=False,
                hovertemplate=hover.replace(
                    "<extra>", "<br>outside the size range<extra>"
                ),
                meta={"role": "outside", "key": group},
            )
        )
    if support is not None:
        figure.add_trace(
            go.Scatter(
                x=support,
                y=values[np.isin(curve.sizes, support)],
                mode="markers",
                marker={
                    "color": color,
                    "size": 8,
                    "line": {"color": "white", "width": 2},
                },
                legendgroup=group,
                showlegend=False,
                hovertemplate=hover.replace("<extra>", "<br>support point<extra>"),
                meta={"role": "support", "key": group},
            )
        )


def _add_cost_title(figure: go.Figure, text: str, plot: PlotSettings) -> None:
    """Write the cost axis title above the plot area, left-aligned.

    A title rotated along the axis is cut off when the plot is lower than
    the text is long (small window, large legend); above the plot the text
    has the width of the figure at any size.
    """
    line_px = 1.3 * plot.font_size
    figure.add_annotation(
        name=COST_TITLE_NAME,
        text=text,
        xref="paper",
        yref="paper",
        x=0,
        y=1,
        xanchor="left",
        yanchor="bottom",
        yshift=4,
        align="left",
        showarrow=False,
    )
    lines = text.count("<br>") + 1
    figure.layout.margin.t += int(round(lines * line_px)) + 4


def build_figure(
    curves: Sequence[Curve], plot: PlotSettings | None = None
) -> go.Figure:
    """Build a figure from curves.

    :param curves: Curves from ``compute_curves``; they share a size unit.
    :param plot: Appearance; None uses the defaults.
    :return: Figure with one line per curve, plus band, faded out-of-range
        part and support markers where they apply. The cost axis title is
        the annotation named :data:`COST_TITLE_NAME` above the plot area. Curves without a value
        for the quantity (no fixed operation and maintenance cost) and
        hidden curves are left out.
    """
    plot = plot or PlotSettings()
    overrides = plot.styles or {}
    defaults = style_sequence([curve.function for curve in curves])
    figure = go.Figure()
    for curve, default in zip(curves, defaults):
        style = {
            **default,
            **overrides.get(curve.key, {}),
            **overrides.get(curve.ref, {}),
        }
        if style.get("hidden"):
            continue
        _add_curve(figure, curve, plot, style)
    x_title, y_title = _axis_titles(curves, plot.quantity)
    figure.update_layout(
        template=plot.template,
        # pinned to the top edge: plotly centres a title in the top margin,
        # which grows with the lines of the cost axis title below it
        title={
            "text": plot.title,
            "yref": "container",
            "y": 1,
            "yanchor": "top",
            "pad": {"t": 12},
        },
        font={"family": FONT_FAMILY, "size": plot.font_size, "color": TEXT_COLOR},
        legend=legend_below(),
        margin={"l": 60, "r": 20, "t": 50 if plot.title else 12, "b": 60},
        hovermode="closest",
        xaxis=axis_layout(x_title, log=plot.log_x, minor_grid=plot.minor_grid),
        yaxis=axis_layout("", log=plot.log_y, minor_grid=plot.minor_grid),
    )
    if figure.data:
        _add_cost_title(figure, y_title, plot)
    if plot.probe_size is not None:
        figure.add_vline(
            x=plot.probe_size, line={"color": "#57606a", "dash": "dash", "width": 1}
        )
    if not figure.data:
        # nothing to read off: no axes with placeholder units, only the message
        figure.update_layout(xaxis={"visible": False}, yaxis={"visible": False})
        figure.add_annotation(
            text="No cost function to show",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
    return figure


def plot_cost_functions(
    functions: Iterable[CostFunction],
    settings: CurveSettings | None = None,
    plot: PlotSettings | None = None,
    *,
    origins: Sequence[str] | None = None,
) -> go.Figure:
    """Plot the investment cost of cost functions over the size.

    :param functions: Cost functions; those with another size unit than the
        active one are left out.
    :param settings: Curve calculation; None uses the defaults.
    :param plot: Appearance; None plots the specific cost.
    :param origins: Name of the data origin of each function, to compare
        functions with the same key; put ``"origin"`` into
        ``PlotSettings.legend_fields`` to show it in the legend.
    :return: Plotly figure.
    """
    curves, _ = compute_curves(functions, settings, origins=origins)
    return build_figure(curves, plot)


def plot_fixed_om(
    functions: Iterable[CostFunction],
    settings: CurveSettings | None = None,
    plot: PlotSettings | None = None,
    *,
    origins: Sequence[str] | None = None,
) -> go.Figure:
    """Plot the fixed operation and maintenance cost over the size.

    :param functions: Cost functions; those without ``fixed_om`` are left out.
    :param settings: Curve calculation; None uses the defaults.
    :param plot: Appearance; its quantity is replaced by ``"fixed_om"``.
    :param origins: Name of the data origin of each function, see
        :func:`plot_cost_functions`.
    :return: Plotly figure.
    """
    fields = {} if plot is None else dict(plot.__dict__)
    fields["quantity"] = "fixed_om"
    curves, _ = compute_curves(functions, settings, origins=origins)
    return build_figure(curves, PlotSettings(**fields))


def plot_fit(
    sizes: Sequence[float],
    costs: Sequence[float],
    result: FitResult,
    *,
    size_unit: str = "",
    cost_unit: str = "",
    title: str | None = None,
) -> go.Figure:
    """Plot data points and the form fitted to them.

    :param sizes: Sizes of the data points.
    :param costs: Costs of the data points, on the basis used in the fit.
    :param result: Result of ``fit_cost_form``.
    :param size_unit: Unit of the sizes for the axis title.
    :param cost_unit: Unit of the costs for the axis title.
    :param title: Figure title; None shows the form kind and R².
    :return: Plotly figure with the points and the fitted curve.
    """
    x = np.asarray(sizes, dtype=float)
    grid = (
        np.geomspace(x.min(), x.max(), 100)
        if x.min() > 0
        else np.linspace(x.min(), x.max(), 100)
    )
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=grid,
            y=np.broadcast_to(result.form.evaluate(grid), grid.shape),
            mode="lines",
            line={"color": CATEGORICAL[0], "width": 2},
            name="Fitted form",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=x,
            y=np.asarray(costs, dtype=float),
            mode="markers",
            marker={"color": "#24292f", "size": 8},
            name="Data points",
        )
    )
    figure.update_layout(
        template="plotly_white",
        title=title or f"{result.form.kind}, R² = {result.r_squared:.4f}",
        font={"family": FONT_FAMILY, "size": 13, "color": TEXT_COLOR},
        legend=legend_below(),
        xaxis=axis_layout(f"Size in {size_unit}" if size_unit else "Size"),
        yaxis=axis_layout(f"Cost in {cost_unit}" if cost_unit else "Cost"),
    )
    return figure


def price_index_levels(
    index: PriceIndex, base_year: int, start_year: int, end_year: int
) -> dict[int, float]:
    """Price level of each year relative to a base year.

    :param index: Price index.
    :param base_year: Year with the level 100.
    :param start_year: First year of the result.
    :param end_year: Last year of the result.
    :return: Level by year, 100 in ``base_year``; a year without a rate
        keeps the level of the year before, as in ``PriceIndex.factor``.
    """
    first = min(start_year, base_year)
    level = 1.0
    levels = {first: level}
    for year in range(first + 1, max(end_year, base_year) + 1):
        level *= 1.0 + index.rates.get(year, 0.0)
        levels[year] = level
    base = levels[base_year]
    return {
        year: 100.0 * value / base
        for year, value in levels.items()
        if start_year <= year <= end_year
    }


def plot_price_index(
    indices: Mapping[str, PriceIndex],
    *,
    base_year: int | None = None,
    start_year: int | None = None,
    end_year: int | None = None,
    mark_years: Iterable[int] = (),
    font_size: int = 12,
) -> go.Figure:
    """Plot one or several price indices as price levels over the years.

    :param indices: Price index by display name; several are compared in
        one figure.
    :param base_year: Year with the level 100; None uses the first year
        that every index covers.
    :param start_year: First year shown; None uses the base year.
    :param end_year: Last year shown; None uses the last year of any index.
    :param mark_years: Years marked by vertical lines, e.g. the price years
        of the selected functions and the target year.
    :param font_size: Base font size in px.
    :return: Plotly figure with one line per index.
    """
    figure = go.Figure()
    covered = [index for index in indices.values() if index.rates]
    if covered:
        if base_year is None:
            base_year = max(min(index.rates) for index in covered) - 1
        start = base_year if start_year is None else start_year
        end = (
            max(max(index.rates) for index in covered) if end_year is None else end_year
        )
        for position, (name, index) in enumerate(indices.items()):
            levels = price_index_levels(index, base_year, start, end)
            figure.add_trace(
                go.Scatter(
                    x=list(levels),
                    y=list(levels.values()),
                    mode="lines",
                    line={
                        "color": CATEGORICAL[position % len(CATEGORICAL)],
                        "width": 2,
                    },
                    name=name,
                    hovertemplate=f"{name}<br>%{{x}}: %{{y:.1f}}<extra></extra>",
                )
            )
        for year in sorted(set(mark_years)):
            if start <= year <= end:
                figure.add_vline(
                    x=year, line={"color": "#4d748f", "dash": "dot", "width": 1}
                )
    figure.update_layout(
        template="plotly_white",
        font={"family": FONT_FAMILY, "size": font_size, "color": TEXT_COLOR},
        showlegend=len(indices) > 1,
        legend=legend_below(),
        margin={"l": 50, "r": 10, "t": 10, "b": 40},
        xaxis=axis_layout("Year", tickformat="d"),
        yaxis=axis_layout(
            f"Price level ({base_year} = 100)"
            if base_year is not None
            else "Price level"
        ),
    )
    return figure
