"""Component tree of the cost function explorer.

The screen is one grid: a header band, a control pane with tabs (data,
selection, cost, uncertainty, prices), the plot and a details pane with tabs
(function details, probe, fit and calibrate, plot settings, export). All
components carry the class names of ``assets/style.css``; the panels of a tab
group stay mounted and are hidden, so their controls keep their values.

Ported from the Uni Kassel cost function module v3.0.0 (explorer layout,
restructured into tabs).

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from dash import dcc, html

from energy_technology_catalogs.costs import TechnologyType
from energy_technology_catalogs.costs.viz.explorer import state


CONTROL_TABS = {
    "data": "Data",
    "selection": "Selection",
    "cost": "Cost",
    "uncertainty": "Uncertainty",
    "prices": "Prices",
}
DETAIL_TABS = {
    "functions": "Function details",
    "probe": "Probe",
    "fit": "Fit and calibrate",
    "plot": "Plot settings",
    "export": "Export",
}
TAB_GROUPS = {"control": CONTROL_TABS, "details": DETAIL_TABS}
DEFAULT_TABS = {"control": "selection", "details": "functions"}

QUANTITY_LABELS = {
    "specific": "Specific cost",
    "absolute": "Absolute cost",
    "fixed_om": "Fixed O&M",
}

FLAGS = (
    "include_installation",
    "include_tax",
    "extrapolate",
    "mark_range_limits",
    "log_x",
    "log_y",
    "minor_grid",
    "show_uncertainty",
    "adjust_prices",
)
"""Controls shown as a checkbox (value ``["on"]`` or ``[]``)."""

STORED = ("quantity", "probe_size")
"""Controls kept in a store and set by buttons."""

SETTINGS: dict[str, tuple[str, str]] = {
    name: (f"ctl-{name}", "data" if name in STORED else "value")
    for name in state.CONTROLS
}
"""Component id and property of every control of ``state.CONTROLS``; the
order is the order of the callback arguments and of the session file."""

CHOICE_LABELS: dict[str, dict[str, str]] = {
    "distribution": {
        "data": "From the data (uniform)",
        "uniform": "Uniform",
        "triangular": "Triangular",
        "normal": "Normal",
        "laplace": "Laplace",
    },
    "output_mode": {
        "relative_mean_preserving": "Relative, mean kept",
        "relative": "Relative",
    },
    "price_index": dict(state.PRICE_INDEX_NAMES),
    "compare_index": {"none": "None", **state.PRICE_INDEX_NAMES},
}

FIT_KIND_LABELS = {
    kind: kind.replace("_", " ").capitalize() for kind in state.FIT_KINDS
}
CALIBRATION_LABELS = {
    "proportional": "Scale the whole curve",
    "vertical_shift": "Shift the curve",
    "coefficient": "Scale the coefficient",
}


def to_component(name: str, value: Any) -> Any:
    """Value of a control in the form its component holds.

    :param name: Control id of ``state.CONTROLS``.
    :param value: Value as in a session file (bool, number, text or None).
    :return: ``["on"]``/``[]`` for a checkbox, text for a text input, the
        value itself otherwise.
    """
    if name in FLAGS:
        if isinstance(value, list | tuple):
            return ["on"] if value else []
        return ["on"] if value else []
    if name in STORED or name in state.CHOICES or name == "size_unit":
        return value
    return "" if value is None else str(value)


def from_component(name: str, value: Any) -> Any:
    """Value of a control for a session file (checkbox as a boolean)."""
    if name in FLAGS:
        return bool(value)
    return value


# ----------------------------------------------------------------------
# Building blocks
# ----------------------------------------------------------------------


def _field(label: str, control: Any, span: int = 6, target: str | None = None) -> Any:
    """Label above a control in ``span`` of 12 columns."""
    return html.Div(
        [html.Label(label, htmlFor=target, className="etc-label"), control],
        className=f"etc-field etc-field--{span}",
    )


def _text(name: str, placeholder: str = "", **options: Any) -> dcc.Input:
    """Text input; the value is sent when the field is left or on Enter."""
    return dcc.Input(
        id=name,
        type="text",
        debounce=True,
        placeholder=placeholder,
        className="etc-input",
        **options,
    )


def _select(name: str, options: Any, value: Any = None, **more: Any) -> dcc.Dropdown:
    """Dropdown with one value."""
    more.setdefault("clearable", False)
    return dcc.Dropdown(
        id=name, options=options, value=value, className="etc-dropdown", **more
    )


def _options(labels: dict[str, str]) -> list[dict[str, str]]:
    return [{"label": label, "value": value} for value, label in labels.items()]


def _button(label: str, name: Any, kind: str = "") -> html.Button:
    """Text button; ``kind`` is ``"primary"`` or ``"plain"``."""
    classes = "etc-button" + (f" etc-button--{kind}" if kind else "")
    return html.Button(label, id=name, className=classes, type="button")


def _control_text(name: str, label: str, span: int, placeholder: str = "") -> Any:
    target = SETTINGS[name][0]
    control = _text(target, placeholder, value=to_component(name, state.CONTROLS[name]))
    return _field(label, control, span, target)


def _control_select(name: str, label: str, span: int) -> Any:
    target = SETTINGS[name][0]
    control = _select(target, _options(CHOICE_LABELS[name]), state.CONTROLS[name])
    return _field(label, control, span, target)


def _check(name: str, label: str, span: int = 6) -> dcc.Checklist:
    return dcc.Checklist(
        id=SETTINGS[name][0],
        options=[{"label": label, "value": "on"}],
        value=to_component(name, state.CONTROLS[name]),
        className=f"etc-check etc-field--{span}",
    )


def _note(name: str, text: str = "") -> html.P:
    return html.P(text, id=name, className="etc-note")


def tab_class(active: bool) -> str:
    """Class of a tab button."""
    return "etc-tab etc-tab--active" if active else "etc-tab"


def segment_class(active: bool) -> str:
    """Class of a button of the quantity switch."""
    return "etc-button etc-button--pressed" if active else "etc-button"


def _tabs(group: str, panels: dict[str, list[Any]]) -> list[Any]:
    """Tab buttons and the panels of a group; one panel is visible."""
    active = DEFAULT_TABS[group]
    buttons = html.Div(
        [
            html.Button(
                label,
                id=f"{group}-tab-{key}",
                className=tab_class(key == active),
                type="button",
            )
            for key, label in TAB_GROUPS[group].items()
        ],
        className="etc-tabs",
    )
    bodies = [
        html.Div(
            panels[key],
            id=f"{group}-panel-{key}",
            className="etc-tab-panel",
            hidden=key != active,
        )
        for key in TAB_GROUPS[group]
    ]
    return [buttons, *bodies, dcc.Store(id=f"{group}-tab", data=active)]


def _graph(name: str, empty: str = "") -> dcc.Graph:
    """Graph that fills its box; ``empty`` is shown until a figure is drawn."""
    blank = {
        "layout": {
            "xaxis": {"visible": False},
            "yaxis": {"visible": False},
            "margin": {"l": 10, "r": 10, "t": 10, "b": 10},
            "annotations": [
                {
                    "text": empty,
                    "xref": "paper",
                    "yref": "paper",
                    "x": 0.5,
                    "y": 0.5,
                    "showarrow": False,
                    "font": {"size": 12, "color": "#4d748f"},
                }
            ],
        }
    }
    return dcc.Graph(
        id=name,
        figure=blank,
        responsive=True,
        config={"displayModeBar": False, "displaylogo": False},
    )


# ----------------------------------------------------------------------
# Panels
# ----------------------------------------------------------------------


def _data_panel(origins: Sequence[str]) -> list[Any]:
    catalogs = [
        {"label": state.catalog_label(name), "value": name}
        for name in state.CATALOG_ORIGINS
    ]
    return [
        html.Div(
            [
                _field(
                    "Catalog data",
                    dcc.Checklist(
                        id="origin-checklist",
                        options=catalogs,
                        value=list(origins),
                        className="etc-check etc-check--list",
                    ),
                    12,
                ),
                _field(
                    "Add functions from a file (CSV, XLSX, JSON)",
                    dcc.Upload(
                        _button("Choose file", "upload-functions-button"),
                        id="upload-functions",
                        accept=".csv,.xlsx,.json",
                        className="etc-upload",
                    ),
                    12,
                ),
            ],
            className="etc-form",
        ),
        html.Div(id="origin-table", className="etc-scroll"),
        _note("comparison-note"),
        _note(
            "data-note",
            "Functions you add, fit or calibrate stay in this browser session; "
            "save the session on the Export tab to keep them.",
        ),
    ]


def _selection_panel() -> list[Any]:
    return [
        html.Div(
            [
                _field(
                    "Add all of a technology type",
                    _select("type-choice", [], placeholder="Technology type"),
                    8,
                    "type-choice",
                ),
                _field(" ", _button("Add type", "add-type"), 4),
            ],
            className="etc-form",
        ),
        html.Div(id="selection-rows", className="etc-scroll etc-rows"),
        html.Div(
            [
                html.Div(
                    _button("Add row", "add-row", "primary"),
                    className="etc-field etc-field--4",
                ),
                html.Div(
                    _button("Remove all", "remove-all"),
                    className="etc-field etc-field--4",
                ),
                html.Div(
                    _select(
                        SETTINGS["size_unit"][0],
                        [],
                        placeholder="Unit",
                        clearable=True,
                    ),
                    className="etc-field etc-field--4",
                ),
            ],
            className="etc-form",
        ),
        _note("selection-note", "Add a row and choose a technology to plot its cost."),
    ]


def _cost_panel() -> list[Any]:
    return [
        html.Div(
            [
                _check("include_installation", "With planning and installation", 12),
                _check("include_tax", "With value-added tax", 12),
                _check("extrapolate", "Extrapolate outside the size range", 12),
                _check("mark_range_limits", "Fade values outside the size range", 12),
                _control_text("size_min", "Size from", 3, "auto"),
                _control_text("size_max", "Size to", 3, "auto"),
                _check("log_x", "Log size", 3),
                _check("log_y", "Log cost", 3),
            ],
            className="etc-form",
        ),
        html.P(
            "Outside its size range a function keeps the specific cost of the "
            "range limit unless extrapolation is on. Extrapolation and fading "
            'change the plot only when "Size from" or "Size to" reaches beyond '
            "the size range of a function.",
            className="etc-note",
        ),
    ]


def _uncertainty_panel() -> list[Any]:
    return [
        html.Div(
            [
                _check("show_uncertainty", "Show uncertainty bands", 12),
                _control_select("distribution", "Distribution", 6),
                _control_select("output_mode", "Deviation applies", 6),
                _control_text("q_low", "Lower quantile", 4),
                _control_text("q_high", "Upper quantile", 4),
                _control_text("coverage", "Coverage of bounds", 4),
            ],
            className="etc-form",
        ),
        _note("uncertainty-note"),
    ]


def _prices_panel() -> list[Any]:
    return [
        html.Div(
            [
                _check("adjust_prices", "Adjust all functions to one price year", 12),
                _control_text("target_year", "Target price year", 4),
                _control_select("price_index", "Price index", 8),
                _control_select("compare_index", "Compare with", 8),
                _control_text("constant_rate_percent", "Rate in % per year", 4),
                html.Div(
                    dcc.Upload(
                        _button("Choose index file (CSV, XLSX)", "upload-index-button"),
                        id="upload-index",
                        accept=".csv,.xlsx",
                        className="etc-upload",
                    ),
                    className="etc-field etc-field--12",
                ),
            ],
            className="etc-form",
        ),
        _note("price-file-note"),
        html.Div(_graph("price-graph"), className="etc-preview"),
        _note("price-note"),
    ]


def _fit_panel() -> list[Any]:
    types = [{"label": t.label(), "value": t.value} for t in TechnologyType]
    fit_fields = html.Div(
        [
            _field(
                "Name of the new function",
                _text("fit-name", "My offer"),
                12,
                "fit-name",
            ),
            _field(
                "Technology type",
                _select("fit-type", types, types[0]["value"]),
                6,
                "fit-type",
            ),
            _field("Size unit", _text("fit-unit", value="kW"), 3, "fit-unit"),
            _field(
                "Year",
                _text("fit-year", value=str(state.CONTROLS["target_year"])),
                3,
                "fit-year",
            ),
            _field(
                "Form",
                _select("fit-kind", _options(FIT_KIND_LABELS), "power_law"),
                6,
                "fit-kind",
            ),
            _field(
                "Costs are",
                _select(
                    "fit-basis",
                    _options(
                        {"specific": "Specific (per size unit)", "absolute": "Absolute"}
                    ),
                    "specific",
                ),
                6,
                "fit-basis",
            ),
            html.Div(
                _button("Fit and add", "fit-run", "primary"),
                className="etc-field etc-field--12",
            ),
        ],
        className="etc-form",
    )
    calibrate = html.Div(
        [
            _field(
                "Function to calibrate",
                _select("calibrate-function", [], placeholder="Selected function"),
                5,
                "calibrate-function",
            ),
            _field(
                "Method",
                _select(
                    "calibrate-method", _options(CALIBRATION_LABELS), "proportional"
                ),
                4,
                "calibrate-method",
            ),
            _field(" ", _button("Calibrate", "calibrate-run"), 3),
        ],
        className="etc-form",
    )
    return [
        html.Div(
            [
                _field(
                    "Data points: size and cost per line",
                    dcc.Textarea(
                        id="fit-points",
                        className="etc-textarea",
                        placeholder="10; 1700\n100; 950\n1000; 530",
                    ),
                    3,
                    "fit-points",
                ),
                html.Div(
                    fit_fields,
                    className="etc-field etc-field--4 etc-field--scroll",
                ),
                html.Div(
                    [
                        calibrate,
                        _note(
                            "fit-note",
                            "Paste data points, then fit a form to them or calibrate "
                            "a selected function to the first point.",
                        ),
                        html.Div(
                            _graph("fit-graph", "The fitted form is shown here."),
                            className="etc-preview",
                        ),
                    ],
                    className="etc-field etc-field--5 etc-fit-result",
                ),
            ],
            className="etc-form etc-form--top etc-form--fill",
        )
    ]


def _plot_settings_panel() -> list[Any]:
    return [
        html.Div(id="style-table", className="etc-scroll"),
        html.Div(
            [_check("minor_grid", "Minor gridlines", 3)],
            className="etc-form",
        ),
        html.Details(
            [
                html.Summary("Title and font"),
                html.Div(
                    [
                        _control_text("title", "Plot title", 6),
                        _control_text("font_size", "Font size", 3),
                        _control_text("band_opacity", "Band opacity", 3),
                    ],
                    className="etc-form",
                ),
            ],
            className="etc-more",
        ),
    ]


def _export_panel() -> list[Any]:
    def action(label: str, button: Any) -> Any:
        return _field(label, button, 3)

    return [
        html.Div(
            [
                action("Plotted curves", _button("Download CSV", "export-csv")),
                action(
                    "Workbook with live formulas",
                    _button("Download Excel", "export-xlsx"),
                ),
                action(
                    "Page that works without Python",
                    _button("Download HTML", "export-html"),
                ),
                action(
                    "Selection, settings, added functions",
                    _button("Save session", "export-session"),
                ),
                action(
                    "Continue an earlier session",
                    dcc.Upload(
                        _button("Load session", "session-upload-button"),
                        id="session-upload",
                        accept=".json",
                        className="etc-upload",
                    ),
                ),
            ],
            className="etc-form",
        ),
        _note(
            "export-note",
            "Exports contain the selected functions with the current settings.",
        ),
        _note("session-note"),
        dcc.Download(id="download"),
    ]


def _split(name: str, label: str, orientation: str) -> html.Div:
    """Handle on a pane border; ``assets/resize.js`` moves the border.

    :param name: ``"controls"`` or ``"details"`` (the pane it resizes).
    :param label: Accessible name of the handle.
    :param orientation: Direction of the border line, ``"vertical"`` or
        ``"horizontal"``.
    """
    return html.Div(
        id=f"split-{name}",
        className=f"etc-split etc-split--{name}",
        role="separator",
        tabIndex=0,
        title="Drag to resize, double-click to reset",
        **{"aria-label": label, "aria-orientation": orientation},
    )


def build_layout(origins: Sequence[str] = ()) -> html.Div:
    """Component tree of the explorer.

    :param origins: Names of the catalog origins ticked at the start (of
        ``state.CATALOG_ORIGINS``).
    :return: Root component with the class ``etc-app``.
    """
    control_panels = {
        "data": _data_panel(origins),
        "selection": _selection_panel(),
        "cost": _cost_panel(),
        "uncertainty": _uncertainty_panel(),
        "prices": _prices_panel(),
    }
    detail_panels = {
        "functions": [html.Div(id="details-table", className="etc-scroll")],
        "probe": [
            html.Div(
                [
                    _field(
                        "Size in the size unit of the plot",
                        _text("probe-input"),
                        3,
                        "probe-input",
                    ),
                    _field(
                        " ",
                        _button("Show cost at this size", "probe-show", "primary"),
                        3,
                    ),
                ],
                className="etc-form",
            ),
            html.Div(id="probe-table", className="etc-scroll"),
        ],
        "fit": _fit_panel(),
        "plot": _plot_settings_panel(),
        "export": _export_panel(),
    }
    stores = [
        dcc.Store(id="rows", data=[state.empty_row()]),
        dcc.Store(id="styles", data={}),
        dcc.Store(id="extra", data=[]),
        dcc.Store(id="origins", data=list(origins)),
        dcc.Store(id="selected", data=[]),
        dcc.Store(id="added"),
        dcc.Store(id="fit-report"),
        dcc.Store(id="price-file"),
        dcc.Store(id=SETTINGS["quantity"][0], data=state.CONTROLS["quantity"]),
        dcc.Store(id=SETTINGS["probe_size"][0], data=state.CONTROLS["probe_size"]),
    ]
    return html.Div(
        [
            html.Header(
                [
                    html.H1("Cost function explorer", className="etc-title"),
                    html.Span("energy-technology-catalogs", className="etc-subtitle"),
                    html.Span(id="status", className="etc-status"),
                ],
                className="etc-header",
            ),
            html.Section(
                _tabs("control", control_panels),
                className="etc-pane etc-pane--controls",
            ),
            html.Section(
                [
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.Button(
                                        label,
                                        id=f"quantity-{key}",
                                        className=segment_class(
                                            key == state.CONTROLS["quantity"]
                                        ),
                                        type="button",
                                    )
                                    for key, label in QUANTITY_LABELS.items()
                                ],
                                className="etc-segments",
                            ),
                            html.Span(id="plot-note", className="etc-note"),
                        ],
                        className="etc-plot-bar",
                    ),
                    html.P(
                        id="plot-messages",
                        className="etc-note etc-note--warning etc-plot-messages",
                        hidden=True,
                    ),
                    html.Div(_graph("main-graph"), className="etc-plot"),
                ],
                className="etc-pane etc-pane--plot",
            ),
            html.Section(
                _tabs("details", detail_panels),
                className="etc-pane etc-pane--details",
            ),
            html.Footer(id="footer", className="etc-footer"),
            _split("controls", "Resize the settings pane", "vertical"),
            _split("details", "Resize the table pane", "horizontal"),
            *stores,
        ],
        className="etc-app",
    )
