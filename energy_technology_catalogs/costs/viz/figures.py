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

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import plotly.graph_objects as go

from energy_technology_catalogs.costs.core import CostFunction, CostFunctionKey
from energy_technology_catalogs.costs.fitting import FitResult
from energy_technology_catalogs.costs.viz.colors import CATEGORICAL, assign_styles, rgba
from energy_technology_catalogs.costs.viz.curves import (
    Curve,
    CurveSettings,
    compute_curves,
)


FONT_FAMILY = (
    '-apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans", Helvetica, '
    "Arial, sans-serif"
)
QUANTITIES = ("specific", "absolute", "fixed_om")
_OUT_OF_RANGE_OPACITY = 0.4


@dataclass(frozen=True)
class PlotSettings:
    """Appearance of a cost function figure.

    :param quantity: ``"specific"`` (cost per size unit), ``"absolute"``
        (cost of a unit of that size) or ``"fixed_om"`` (fixed operation and
        maintenance cost per size unit and year).
    :param log_x: Logarithmic size axis.
    :param log_y: Logarithmic cost axis.
    :param title: Figure title.
    :param legend_fields: Fields of the function identity in legend labels.
    :param band_opacity: Opacity of the uncertainty bands, 0 to 1.
    :param mark_range_limits: Draw values outside the size range of a
        function faded; if False they are drawn like the rest.
    :param probe_size: Size at which a vertical line is drawn.
    :param template: Plotly template name.
    :param font_size: Base font size in px.
    :param styles: Style overrides by function key with the entries
        ``color``, ``dash``, ``width``, ``label`` and ``hidden``.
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
    styles: Mapping[CostFunctionKey, Mapping[str, Any]] | None = None

    def __post_init__(self) -> None:
        if self.quantity not in QUANTITIES:
            raise ValueError(
                f"quantity must be one of {QUANTITIES}, got '{self.quantity}'."
            )


def _legend_label(curve: Curve, fields: Sequence[str]) -> str:
    """Legend label of a curve from fields of its key."""
    return " | ".join(str(getattr(curve.key, field)) for field in fields)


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
    """Titles of the size and the cost axis with units and price basis."""
    unit = _common(curve.size_unit for curve in curves) or "size unit"
    currency = _common(curve.function.currency for curve in curves) or "currency"
    year = _common(curve.price_year for curve in curves)
    prices = f"{year} prices" if year is not None else "price year of each function"
    if quantity == "fixed_om":
        return (
            f"Size in {unit}",
            f"Fixed operation and maintenance cost in {currency}/({unit}·a), {prices}",
        )
    tax = _common(curve.include_tax for curve in curves)
    installation = _common(curve.include_installation for curve in curves)
    notes = [
        "incl. VAT" if tax else "net",
        "with installation" if installation else "without installation",
        prices,
    ]
    name, cost_unit = (
        ("Specific investment cost", f"{currency}/{unit}")
        if quantity == "specific"
        else ("Investment cost", currency)
    )
    return f"Size in {unit}", f"{name} in {cost_unit} ({', '.join(notes)})"


def _add_curve(
    figure: go.Figure, curve: Curve, plot: PlotSettings, style: Mapping[str, Any]
) -> None:
    """Add the traces of one curve to a figure."""
    values, band, support = _values(curve, plot.quantity)
    if values is None:
        return
    label = str(style.get("label") or _legend_label(curve, plot.legend_fields))
    color = str(style["color"])
    line = {
        "color": color,
        "dash": style["dash"],
        "width": float(style.get("width", 2)),
    }
    group = str(curve.key)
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
            name=label,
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


def build_figure(
    curves: Sequence[Curve], plot: PlotSettings | None = None
) -> go.Figure:
    """Build a figure from curves.

    :param curves: Curves from ``compute_curves``; they share a size unit.
    :param plot: Appearance; None uses the defaults.
    :return: Figure with one line per curve, plus band, faded out-of-range
        part and support markers where they apply. Curves without a value
        for the quantity (no fixed operation and maintenance cost) and
        hidden curves are left out.
    """
    plot = plot or PlotSettings()
    overrides = plot.styles or {}
    defaults = assign_styles([curve.function for curve in curves])
    figure = go.Figure()
    for curve in curves:
        style = {**defaults[curve.key], **overrides.get(curve.key, {})}
        if style.get("hidden"):
            continue
        _add_curve(figure, curve, plot, style)
    x_title, y_title = _axis_titles(curves, plot.quantity)
    figure.update_layout(
        template=plot.template,
        title=plot.title,
        font={"family": FONT_FAMILY, "size": plot.font_size},
        legend={"orientation": "h", "yanchor": "top", "y": -0.18, "x": 0},
        margin={"l": 70, "r": 20, "t": 50 if plot.title else 20, "b": 60},
        hovermode="closest",
        xaxis={"title": x_title, "type": "log" if plot.log_x else "linear"},
        yaxis={"title": y_title, "type": "log" if plot.log_y else "linear"},
    )
    if plot.probe_size is not None:
        figure.add_vline(
            x=plot.probe_size, line={"color": "#57606a", "dash": "dash", "width": 1}
        )
    if not figure.data:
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
) -> go.Figure:
    """Plot the investment cost of cost functions over the size.

    :param functions: Cost functions; those with another size unit than the
        active one are left out.
    :param settings: Curve calculation; None uses the defaults.
    :param plot: Appearance; None plots the specific cost.
    :return: Plotly figure.
    """
    curves, _ = compute_curves(functions, settings)
    return build_figure(curves, plot)


def plot_fixed_om(
    functions: Iterable[CostFunction],
    settings: CurveSettings | None = None,
    plot: PlotSettings | None = None,
) -> go.Figure:
    """Plot the fixed operation and maintenance cost over the size.

    :param functions: Cost functions; those without ``fixed_om`` are left out.
    :param settings: Curve calculation; None uses the defaults.
    :param plot: Appearance; its quantity is replaced by ``"fixed_om"``.
    :return: Plotly figure.
    """
    fields = {} if plot is None else dict(plot.__dict__)
    fields["quantity"] = "fixed_om"
    curves, _ = compute_curves(functions, settings)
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
        font={"family": FONT_FAMILY, "size": 13},
        legend={"orientation": "h", "yanchor": "top", "y": -0.18, "x": 0},
        xaxis={"title": f"Size in {size_unit}" if size_unit else "Size"},
        yaxis={"title": f"Cost in {cost_unit}" if cost_unit else "Cost"},
    )
    return figure
