"""Tests of the line styles and the plotly figures.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

import dataclasses

import numpy as np
import plotly.graph_objects as go
import pytest

from energy_technology_catalogs.costs import FunctionRef, fit_cost_form, viz
from energy_technology_catalogs.costs.viz import (
    CurveSettings,
    PlotSettings,
    assign_styles,
    build_figure,
    compute_curves,
    plot_cost_functions,
    plot_fit,
    plot_fixed_om,
)
from energy_technology_catalogs.costs.viz.colors import (
    CATEGORICAL,
    DASHES,
    rgba,
    style_sequence,
)

from .conftest import make_function


def cost_title(figure) -> str:
    """Text of the cost axis title (an annotation above the plot area)."""
    (title,) = [a for a in figure.layout.annotations if a.name == "cost-title"]
    return title.text


def traces(figure, role):
    return [trace for trace in figure.data if (trace.meta or {}).get("role") == role]


def finite(values):
    array = np.asarray(values, dtype=float)
    return array[np.isfinite(array)]


# ---------------------------------------------------------------- styles


def test_style_sequence_separates_equal_keys(power_fn, absolute_fn, area_fn):
    twin = dataclasses.replace(power_fn, tax_rate=0.07)
    first, second = style_sequence([power_fn, twin])
    assert first["color"] == second["color"]
    assert first["dash"] != second["dash"]

    functions = [power_fn, absolute_fn, area_fn]
    keys = [function.key for function in functions]
    assert assign_styles(functions) == dict(zip(keys, style_sequence(functions)))
    assert assign_styles([power_fn, twin]) == {power_fn.key: first}


def test_two_origins_are_two_legend_entries(power_fn):
    twin = dataclasses.replace(power_fn, tax_rate=0.07)
    curves, _ = compute_curves([power_fn, twin], origins=["a", "b"])
    plot = PlotSettings(
        legend_fields=("technology", "origin"), origin_labels={"a": "A", "b": "B"}
    )
    lines = traces(build_figure(curves, plot), "curve")
    assert [line.name for line in lines] == ["test_heat_pump | A", "test_heat_pump | B"]
    assert lines[0].line.dash != lines[1].line.dash
    assert lines[0].legendgroup != lines[1].legendgroup

    by_name = PlotSettings(legend_fields=("technology", "origin"))
    assert (
        traces(build_figure(curves, by_name), "curve")[1].name == "test_heat_pump | b"
    )

    hidden = dataclasses.replace(
        plot, styles={FunctionRef("b", power_fn.key): {"hidden": True}}
    )
    assert [line.name for line in traces(build_figure(curves, hidden), "curve")] == [
        "test_heat_pump | A"
    ]
    black = dataclasses.replace(plot, styles={power_fn.key: {"color": "#000000"}})
    assert [
        line.line.color for line in traces(build_figure(curves, black), "curve")
    ] == [
        "#000000",
        "#000000",
    ]
    one = dataclasses.replace(
        plot,
        styles={
            power_fn.key: {"color": "#000000"},
            FunctionRef("b", power_fn.key): {"color": "#ff0000"},
        },
    )
    assert [line.line.color for line in traces(build_figure(curves, one), "curve")] == [
        "#000000",
        "#ff0000",
    ]

    figure = plot_cost_functions([power_fn, twin], plot=plot, origins=["a", "b"])
    assert len(traces(figure, "curve")) == 2
    assert (
        len(traces(plot_fixed_om([power_fn, twin], origins=["a", "b"]), "curve")) == 2
    )


def test_one_hue_per_type_and_distinct_dashes(power_fn, absolute_fn, area_fn):
    styles = assign_styles([power_fn, absolute_fn, area_fn])
    assert styles[power_fn.key]["color"] == styles[absolute_fn.key]["color"]
    assert styles[power_fn.key]["dash"] != styles[absolute_fn.key]["dash"]
    assert styles[area_fn.key]["color"] != styles[power_fn.key]["color"]
    assert styles[area_fn.key]["dash"] == DASHES[0]


def test_styles_deterministic_and_never_a_generated_colour(registry):
    functions = list(registry)
    assert assign_styles(functions) == assign_styles(functions)
    assert {style["color"] for style in assign_styles(functions).values()} <= set(
        CATEGORICAL
    )


def test_ninth_type_reuses_first_hue_with_next_dash():
    from energy_technology_catalogs.costs import TechnologyType

    kinds = list(TechnologyType)[:9]
    functions = [
        make_function(technology=f"t{i}", technology_type=kind)
        for i, kind in enumerate(kinds)
    ]
    styles = assign_styles(functions)
    first, ninth = styles[functions[0].key], styles[functions[8].key]
    assert ninth["color"] == first["color"] == CATEGORICAL[0]
    assert ninth["dash"] == DASHES[1] and first["dash"] == DASHES[0]


def test_rgba():
    assert rgba("#ff8000", 0.5) == "rgba(255,128,0,0.5)"
    with pytest.raises(ValueError):
        rgba("red", 0.5)


# --------------------------------------------------------------- figures


def test_trace_per_curve(power_fn, absolute_fn):
    curves, _ = compute_curves([power_fn, absolute_fn])
    figure = build_figure(curves)
    lines = traces(figure, "curve")
    assert [line.name for line in lines] == [
        "test_heat_pump | synthetic A | 2025",
        "test_heat_pump | synthetic B | 2025",
    ]
    assert len(traces(figure, "band_low")) == 1
    assert len(traces(figure, "band_high")) == 1
    assert traces(figure, "band_high")[0].fill == "tonexty"
    assert sum(bool(trace.showlegend is not False) for trace in figure.data) == 2

    short = build_figure(curves, PlotSettings(legend_fields=("source",)))
    assert traces(short, "curve")[0].name == "synthetic A"


def test_quantity_switch(power_fn, absolute_fn, index):
    settings = CurveSettings(target_year=2025, price_index=index)
    curves, _ = compute_curves([power_fn, absolute_fn], settings)

    specific = build_figure(curves, PlotSettings(quantity="specific"))
    assert traces(specific, "curve")[0].y == pytest.approx(curves[0].specific)
    title = cost_title(specific)
    assert "€/kW" in title and "2025 prices" in title and "net" in title
    assert "with installation" in title
    assert specific.layout.xaxis.title.text == "Size in kW"
    assert specific.layout.xaxis.type == "log"

    absolute = build_figure(curves, PlotSettings(quantity="absolute"))
    assert traces(absolute, "curve")[1].y == pytest.approx(curves[1].absolute)
    assert traces(absolute, "band_low")[0].y == pytest.approx(
        curves[0].band_specific[0] * curves[0].sizes
    )
    assert "Investment cost in €<br>(" in cost_title(absolute)

    fixed_om = build_figure(curves, PlotSettings(quantity="fixed_om"))
    lines = traces(fixed_om, "curve")
    assert len(lines) == 1  # absolute_fn has no fixed O&M cost
    assert lines[0].y == pytest.approx(curves[0].fixed_om_specific)
    assert traces(fixed_om, "band_low") == []
    assert "€/(kW·a)" in cost_title(fixed_om)
    assert len(traces(fixed_om, "support")[0].x) == 3

    with pytest.raises(ValueError):
        PlotSettings(quantity="total")


def test_axis_title_names_tax_and_mixed_price_years(power_fn, absolute_fn):
    other_year = make_function(source="synthetic C", price_year=2023)
    curves, _ = compute_curves([power_fn, other_year], CurveSettings(include_tax=True))
    title = cost_title(build_figure(curves)).replace("<br>", " ")
    assert "incl. VAT" in title and "price year of each function" in title


def test_axis_title_stays_net_without_a_tax_rate(power_fn):
    no_rate = make_function(source="synthetic C", tax_rate=0.0)
    with_tax = CurveSettings(include_tax=True)
    curves, _ = compute_curves([no_rate], with_tax)
    assert curves[0].include_tax is False
    title = cost_title(build_figure(curves))
    assert "(net," in title and "VAT" not in title

    curves, _ = compute_curves([power_fn, no_rate], with_tax)
    assert [curve.include_tax for curve in curves] == [True, False]
    title = cost_title(build_figure(curves))
    assert "incl. VAT where a rate is stored" in title


def test_out_of_range_part_is_faded(power_fn):
    curves, _ = compute_curves([power_fn], CurveSettings(size_min=1, size_max=5000))
    figure = build_figure(curves)
    inside = traces(figure, "curve")[0]
    outside = traces(figure, "outside")[0]
    x = np.asarray(inside.x, dtype=float)
    shown = x[np.isfinite(np.asarray(inside.y, dtype=float))]
    assert shown.min() == 10.0 and shown.max() == 1000.0
    assert outside.opacity < 1 and outside.showlegend is False
    faded = x[np.isfinite(np.asarray(outside.y, dtype=float))]
    assert faded.min() == 1.0 and faded.max() == 5000.0
    assert 10.0 in faded and 1000.0 in faded  # joins the curve at the limits

    plain = build_figure(curves, PlotSettings(mark_range_limits=False))
    assert traces(plain, "outside") == []
    assert len(finite(traces(plain, "curve")[0].y)) == len(x)


def test_support_markers_for_piecewise(all_kinds):
    piecewise = all_kinds[-1]
    curves, _ = compute_curves([piecewise, all_kinds[0]])
    markers = traces(build_figure(curves), "support")
    assert len(markers) == 1
    assert list(markers[0].x) == [10.0, 100.0, 1000.0]
    assert list(markers[0].y) == pytest.approx([1200.0, 800.0, 500.0])


def test_probe_line(power_fn):
    curves, _ = compute_curves([power_fn])
    assert len(build_figure(curves).layout.shapes) == 0
    figure = build_figure(curves, PlotSettings(probe_size=200.0))
    assert figure.layout.shapes[0].x0 == 200.0


def test_style_overrides(power_fn, absolute_fn):
    curves, _ = compute_curves([power_fn, absolute_fn])
    styles = {
        power_fn.key: {"color": "#000000", "width": 4, "label": "mine", "dash": "dot"},
        absolute_fn.key: {"hidden": True},
    }
    lines = traces(build_figure(curves, PlotSettings(styles=styles)), "curve")
    assert len(lines) == 1
    assert lines[0].name == "mine"
    assert lines[0].line.color == "#000000" and lines[0].line.width == 4
    assert lines[0].line.dash == "dot"


def test_empty_selection_annotation():
    figure = build_figure([])
    assert len(figure.data) == 0
    assert figure.layout.annotations[0].text == "No cost function to show"


def test_plot_functions(power_fn, absolute_fn, area_fn):
    figure = plot_cost_functions([power_fn, absolute_fn, area_fn])
    assert isinstance(figure, go.Figure)
    assert len(traces(figure, "curve")) == 2  # the m2 function is left out
    fixed_om = plot_fixed_om([power_fn, absolute_fn], plot=PlotSettings(log_y=True))
    assert len(traces(fixed_om, "curve")) == 1
    assert fixed_om.layout.yaxis.type == "log"


def test_plot_fit_has_points_and_curve():
    sizes = [10.0, 30.0, 100.0, 300.0, 1000.0]
    costs = [3000.0 * size**-0.25 for size in sizes]
    result = fit_cost_form(sizes, costs, "power_law")
    figure = plot_fit(sizes, costs, result, size_unit="kW", cost_unit="EUR/kW")
    assert [trace.mode for trace in figure.data] == ["lines", "markers"]
    assert list(figure.data[1].x) == sizes
    assert figure.data[0].y[0] == pytest.approx(costs[0], rel=1e-5)
    assert "power_law" in figure.layout.title.text
    assert figure.layout.xaxis.title.text == "Size in kW"
    assert figure.layout.yaxis.title.text == "Cost in EUR/kW"


def test_costfunction_plot_returns_figure(power_fn):
    figure = power_fn.plot(quantity="absolute", include_tax=True, n_points=10)
    assert isinstance(figure, go.Figure)
    assert "incl. VAT" in cost_title(figure)
    with pytest.raises(TypeError, match="colour"):
        power_fn.plot(colour="red")


def test_public_names():
    assert set(viz.__all__) >= {
        "CurveSettings",
        "Curve",
        "compute_curves",
        "probe",
        "curves_to_frame",
        "PlotSettings",
        "build_figure",
        "plot_cost_functions",
        "plot_fixed_om",
        "plot_fit",
        "assign_styles",
    }
    assert all(hasattr(viz, name) for name in viz.__all__)


def test_currency_label():
    assert viz.currency_label("EUR") == "€"
    assert viz.currency_label("CHF") == "CHF"


def test_plot_price_index_compares_levels(index):
    from energy_technology_catalogs.costs import PriceIndex

    flat = PriceIndex({year: 0.02 for year in range(2020, 2026)})
    figure = viz.plot_price_index(
        {"Synthetic": index, "2 % per year": flat},
        base_year=2020,
        mark_years=[2020, 2025, 2040],
    )
    first, second = figure.data
    assert list(first.x) == list(range(2020, 2026))
    assert first.y[0] == pytest.approx(100.0)
    assert first.y[-1] == pytest.approx(100.0 * index.factor(2020, 2025))
    assert second.y[-1] == pytest.approx(100.0 * 1.02**5)
    assert len(figure.layout.shapes) == 2  # 2040 is outside the years shown
    assert figure.layout.showlegend is True
    assert "2020 = 100" in figure.layout.yaxis.title.text

    single = viz.plot_price_index({"Synthetic": index})
    assert single.layout.showlegend is False
    assert single.data[0].x[0] == 2019 and single.data[0].y[0] == pytest.approx(100.0)
    assert len(viz.plot_price_index({}).data) == 0


def _lines(text: str) -> list[str]:
    return text.split("<br>")


def test_cost_title_is_written_above_the_plot(power_fn):
    figure = plot_cost_functions([power_fn])
    assert figure.layout.yaxis.title.text == ""
    (title,) = [a for a in figure.layout.annotations if a.name == "cost-title"]
    assert (title.x, title.y, title.xanchor, title.yanchor) == (0, 1, "left", "bottom")
    two_lines = figure.layout.margin.t
    one_line = build_figure([]).layout.margin.t
    assert two_lines > one_line + 2 * 13


def test_axes_are_framed(power_fn, index):
    sizes = [10.0, 100.0, 1000.0]
    fit = fit_cost_form(sizes, [3000.0 * size**-0.25 for size in sizes], "power_law")
    figures = [
        plot_cost_functions([power_fn], plot=PlotSettings(log_x=False)),
        plot_fixed_om([power_fn], plot=PlotSettings(log_x=False)),
        plot_fit(sizes, [1.0, 2.0, 3.0], fit),
        viz.plot_price_index({"synthetic": index}),
    ]
    for figure in figures:
        for axis in (figure.layout.xaxis, figure.layout.yaxis):
            assert axis.showline is True and axis.mirror is True
            assert axis.automargin is True and axis.nticks is None
            assert axis.minor.showgrid is not True
    log_axis = plot_cost_functions([power_fn]).layout.xaxis
    assert log_axis.type == "log" and log_axis.nticks == 5


def test_minor_grid_is_optional(power_fn):
    figure = plot_cost_functions([power_fn], plot=PlotSettings(minor_grid=True))
    assert figure.layout.xaxis.minor.showgrid is True
    assert figure.layout.yaxis.minor.showgrid is True


def test_empty_figure_hides_axes():
    figure = build_figure([])
    assert figure.layout.xaxis.visible is False
    assert figure.layout.yaxis.visible is False


def test_axis_title_lines_are_short(power_fn):
    no_rate = make_function(source="synthetic C", tax_rate=0.0, price_year=2023)
    mixed = CurveSettings(include_tax=True)
    curves, _ = compute_curves([power_fn, no_rate], mixed)
    for quantity in ("specific", "absolute", "fixed_om"):
        title = cost_title(build_figure(curves, PlotSettings(quantity=quantity)))
        first, *notes = _lines(title)
        assert len(first) <= 48 and notes
        assert all(len(line) <= 60 for line in notes)
    fixed_om = build_figure(curves, PlotSettings(quantity="fixed_om"))
    assert _lines(cost_title(fixed_om))[0] == "Fixed O&M cost in €/(kW·a)"


def test_long_legend_labels_are_cut(power_fn):
    long_name = "test_" + "very_long_technology_name_" * 5
    function = dataclasses.replace(power_fn, technology=long_name)
    curve = traces(plot_cost_functions([function]), "curve")[0]
    assert len(curve.name) == 60 and "…" in curve.name
    assert curve.name.endswith(str(function.investment_year))
    assert long_name in curve.hovertemplate
    # a short label is kept
    short = traces(plot_cost_functions([power_fn]), "curve")[0]
    assert "…" not in short.name


def test_legend_height_is_limited(power_fn):
    legend = plot_cost_functions([power_fn]).layout.legend
    assert legend.maxheight == 0.25
    assert legend.orientation == "h"


def test_figure_title_stays_above_the_cost_title(power_fn):
    figure = plot_cost_functions([power_fn], plot=PlotSettings(title="Synthetic"))
    title = figure.layout.title
    assert title.text == "Synthetic"
    assert (title.yref, title.y, title.yanchor) == ("container", 1, "top")
    # room for the figure title above the lines of the cost axis title
    plain = plot_cost_functions([power_fn]).layout.margin.t
    assert figure.layout.margin.t - plain >= 2 * 13
