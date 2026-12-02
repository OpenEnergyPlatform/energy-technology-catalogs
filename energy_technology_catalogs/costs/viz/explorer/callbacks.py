"""Callbacks of the cost function explorer.

Every callback reads its inputs, calls functions of ``state``, ``costs.viz``
or ``costs.export`` and returns component properties; no cost is computed
here. One callback owns each output. The stores ``rows``, ``styles``,
``extra`` and the stored controls are also written when a session file is
loaded (``allow_duplicate``).

Callbacks of components that are inserted by another callback (selection
rows, curve style rows) are idempotent: called with the values that are
already stored they return ``no_update``, because the browser calls them
again whenever the rows are drawn.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import base64
import json
import logging
import numbers
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd
from dash import ALL, Dash, Input, Output, State, ctx, dcc, html, no_update

from energy_technology_catalogs.costs import CostFunction, CostFunctionRegistry
from energy_technology_catalogs.costs.viz import (
    build_figure,
    compute_curves,
    plot_price_index,
    write_static_explorer,
)
from energy_technology_catalogs.costs.viz.explorer import layout, state


logger = logging.getLogger(__name__)

MISSING = "–"
PRICE_PREVIEW_YEARS = 5
"""Years shown before the first price year in the price index preview."""


# ----------------------------------------------------------------------
# Plain functions (tested without a browser)
# ----------------------------------------------------------------------


def render(
    registry: CostFunctionRegistry,
    rows: Sequence[Mapping[str, Any]] | None,
    values: Mapping[str, Any],
    styles: Mapping[str, Mapping[str, Any]] | None = None,
    file_rates: Mapping[Any, float] | None = None,
) -> dict[str, Any]:
    """Everything the screen shows for a selection and the control values.

    :param registry: Functions to choose from.
    :param rows: Selection rows.
    :param values: Control values by id of ``state.CONTROLS`` as the
        components hold them.
    :param styles: Curve style overrides.
    :param file_rates: Rates of an uploaded price index.
    :return: Dict with ``functions`` (selected), ``curves`` (plotted),
        ``figure``, ``curve_settings``, ``plot_settings``, ``units``
        (number of selected functions by size unit), ``notes`` (functions
        not shown), ``messages`` (rejected control values) and the texts
        ``plot_note`` and ``band_note``.
    """
    functions = state.selected_functions(registry, rows or [])
    curve_settings, plot_settings, messages = state.settings_from_controls(
        values, file_rates, styles
    )
    units = Counter(function.size_unit for function in functions)
    if curve_settings.size_unit not in units:
        curve_settings = replace(curve_settings, size_unit=None)
    try:
        curves, notes = compute_curves(functions, curve_settings)
    except ValueError as error:
        curves, notes = [], []
        messages.append(f"The curves could not be computed: {error}")
    plot_settings = replace(plot_settings, legend_fields=legend_fields(functions))
    figure = build_figure(curves, plot_settings)
    unit = curves[0].size_unit if curves else ""
    figure.update_layout(uirevision=f"{plot_settings.quantity}|{unit}", autosize=True)
    if curves:
        prices = (
            f"{curve_settings.target_year} prices"
            if curve_settings.target_year is not None
            else "prices of each price year"
        )
        with_tax = sum(curve.include_tax for curve in curves)
        tax = (
            "net"
            if not with_tax
            else (
                "gross" if with_tax == len(curves) else "gross where a rate is stored"
            )
        )
        if curve_settings.include_tax and with_tax < len(curves):
            messages.append(_no_tax_rate_message(len(curves) - with_tax, len(curves)))
        plot_note = (
            f"{len(curves)} function{'' if len(curves) == 1 else 's'} shown, "
            f"{tax}, "
            f"{'with' if curve_settings.include_installation else 'without'} "
            f"installation, {prices}"
        )
    else:
        plot_note = "No function selected"
    with_band = sum(curve.band_specific is not None for curve in curves)
    band_note = (
        "Bands are shown for functions with uncertainty bounds: "
        f"{with_band} of {len(curves)} plotted."
    )
    return {
        "functions": functions,
        "curves": curves,
        "figure": figure,
        "curve_settings": curve_settings,
        "plot_settings": plot_settings,
        "units": dict(units),
        "notes": notes,
        "messages": messages,
        "plot_note": plot_note,
        "band_note": band_note,
    }


def _no_tax_rate_message(without: int, shown: int) -> str:
    """Why value-added tax changes nothing for functions without a tax rate.

    :param without: Number of plotted functions without a tax rate (>= 1).
    :param shown: Number of plotted functions.
    :return: Message for the plot.
    """
    if shown == 1:
        return (
            "No value-added tax rate is stored for the function shown; "
            "its cost stays net."
        )
    if without == shown:
        return (
            "No value-added tax rate is stored for the functions shown; "
            "their costs stay net."
        )
    return (
        f"No value-added tax rate is stored for {without} of the {shown} "
        "functions shown; their costs stay net."
    )


def legend_fields(functions: Sequence[CostFunction]) -> tuple[str, ...]:
    """Key fields that tell the selected functions apart in the legend.

    :param functions: Selected functions.
    :return: The fields of technology, source and investment year whose
        value differs between the functions; technology and year if none
        differs (one function).
    """
    fields = ("technology", "source", "investment_year")
    varying = tuple(
        field
        for field in fields
        if len({getattr(function, field) for function in functions}) > 1
    )
    return varying or ("technology", "investment_year")


def update_rows(
    registry: CostFunctionRegistry,
    rows: Sequence[Mapping[str, Any]] | None,
    fields: Sequence[tuple[Mapping[str, Any], Any]],
    actions: Sequence[Any] = (),
    type_choice: str | None = None,
    added: Mapping[str, Any] | None = None,
) -> list[dict] | None:
    """Selection rows after an edit, or None if nothing changed.

    :param registry: Functions to choose from.
    :param rows: Stored rows.
    :param fields: Id (``index``, ``field``) and value of every dropdown of
        the rendered rows.
    :param actions: Ids of the buttons that were clicked: ``"add-row"``,
        ``"add-type"``, ``"remove-all"``, ``{"type": "row-remove", "index":
        i}`` or ``"added"`` (a function was fitted or calibrated).
    :param type_choice: Technology type of "Add type".
    :param added: ``{"key": [technology, source, year]}`` of the function
        to select for ``"added"``.
    :return: New rows, or None if they equal ``rows`` (the callback then
        returns ``no_update``; the browser calls it for every drawn row).
    """
    old = [dict(row) for row in rows or [state.empty_row()]]
    new = [dict(row) for row in old]
    for ident, value in fields:
        index = ident["index"]
        if 0 <= index < len(new):
            new[index][ident["field"]] = value
    for action in actions:
        if action == "add-row":
            new = state.add_row(new)
        elif action == "remove-all":
            new = [state.empty_row()]
        elif action == "add-type" and type_choice:
            row = {**state.empty_row(), "technology_type": type_choice}
            blank = len(new) == 1 and new[0] == state.empty_row()
            new = [row] if blank else state.add_row(new, row)
        elif action == "added" and added and added.get("key"):
            key = state.key_from_list(added["key"])
            if key not in state.resolve_selection(registry, new):
                row = {
                    **state.empty_row(),
                    "technology": key.technology,
                    "source": key.source,
                    "investment_year": key.investment_year,
                }
                blank = len(new) == 1 and new[0] == state.empty_row()
                new = [row] if blank else state.add_row(new, row)
        elif isinstance(action, Mapping) and action.get("type") == "row-remove":
            new = state.remove_row(new, int(action["index"]))
    new = [state.clean_row(registry, row) for row in new]
    return None if new == old else new


def update_styles(
    functions: Sequence[CostFunction],
    overrides: Mapping[str, Mapping[str, Any]] | None,
    fields: Sequence[tuple[Mapping[str, Any], Any]],
) -> dict | None:
    """Curve style overrides after an edit in the table, or None.

    :param functions: Selected functions in the order of the table rows.
    :param overrides: Stored overrides.
    :param fields: Id (``row``, ``field``) and value of every control of the
        rendered table.
    :return: New overrides, or None if no value differs from the table.
    """
    old = {name: dict(style) for name, style in (overrides or {}).items()}
    new = old
    current = state.style_table(functions, old)
    for ident, value in fields:
        row, field = ident["row"], ident["field"]
        if not 0 <= row < len(current):
            continue
        shown = current[row]
        if field == "shown":
            field, value = "hidden", not value
        elif field == "width":
            try:
                value = float(str(value).replace(",", "."))
            except ValueError:
                continue
        elif field in ("label", "color"):
            value = (value or "").strip()
        if value == shown[field]:
            continue
        new = state.apply_style_edit(new, shown["key"], field, value)
    return None if new == old else new


def cell_text(value: Any) -> str:
    """Display text of a table value (numbers rounded for reading)."""
    if value is None:
        return MISSING
    if isinstance(value, bool) or type(value).__name__ == "bool_":
        return "yes" if value else "no"
    if isinstance(value, numbers.Integral):
        return str(int(value))
    if isinstance(value, numbers.Real):
        number = float(value)
        if number != number:
            return MISSING
        if abs(number) >= 1000:
            return f"{number:,.0f}"
        if abs(number) >= 100:
            return f"{number:.1f}".rstrip("0").rstrip(".")
        return f"{number:.4g}"
    return str(value)


def _is_number(value: Any) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def frame_table(frame: pd.DataFrame, empty: str) -> Any:
    """HTML table of a data frame, or a note if it has no rows."""
    if frame.empty:
        return html.P(empty, className="etc-note etc-note--pad")
    numeric = {
        column: all(_is_number(v) for v in frame[column] if v is not None)
        and any(v is not None for v in frame[column])
        for column in frame.columns
    }

    def cls(column: str) -> str | None:
        return "etc-number" if numeric[column] else None

    head = html.Thead(html.Tr([html.Th(c, className=cls(c)) for c in frame.columns]))
    first = frame.columns[0]

    def cell(row: Mapping[str, Any], column: str) -> html.Td:
        text = cell_text(row[column])
        # the first column is cut by the stylesheet; the title holds it all
        return html.Td(
            text, className=cls(column), title=text if column == first else None
        )

    body = html.Tbody(
        [
            html.Tr([cell(row, column) for column in frame.columns])
            for row in frame.to_dict("records")
        ]
    )
    return html.Table([head, body], className="etc-table")


def _first(value: Any) -> Any:
    """Single value of a row field (rows of a session file may hold lists)."""
    if isinstance(value, list | tuple):
        return value[0] if value else None
    return value


def selection_rows(
    registry: CostFunctionRegistry, rows: Sequence[Mapping[str, Any]]
) -> list[Any]:
    """Selection rows: technology, then source, year, the count, "Remove"."""
    result = []
    for index, row in enumerate(rows):
        row = state.clean_row(registry, row)
        options = state.row_options(registry, row)
        found = len(state.resolve_selection(registry, [row]))
        type_value = _first(row.get("technology_type"))
        all_of = "Technology"
        if type_value:
            labels = {o["value"]: o["label"] for o in options["technology_type"]}
            all_of = f"All: {labels.get(type_value, type_value)}"
        placeholders = {
            "technology": all_of,
            "source": "All sources",
            "investment_year": "All",
        }
        spans = {"technology": 12, "source": 4, "investment_year": 4}
        cells = [
            html.Div(
                dcc.Dropdown(
                    id={"type": "row-field", "field": field, "index": index},
                    options=options[field],
                    value=_first(row.get(field)),
                    placeholder=placeholders[field],
                    className="etc-dropdown",
                ),
                className=f"etc-field etc-field--{spans[field]}",
            )
            for field in placeholders
        ]
        cells.append(
            html.Div(
                [
                    html.Span(f"{found} found", className="etc-note"),
                    html.Button(
                        "Remove",
                        id={"type": "row-remove", "index": index},
                        className="etc-button etc-button--plain",
                        type="button",
                    ),
                ],
                className="etc-field etc-field--4 etc-row-end",
            )
        )
        result.append(html.Div(cells, className="etc-form etc-row"))
    return result


def style_rows(
    functions: Sequence[CostFunction], overrides: Mapping[str, Mapping[str, Any]]
) -> Any:
    """Curve style table: one row of controls per selected function."""
    rows = state.style_table(functions, overrides)
    if not rows:
        return html.P(
            "Select functions to edit their curve styles.",
            className="etc-note etc-note--pad",
        )
    dashes = [{"label": name, "value": name} for name in state.DASH_NAMES]
    body = []
    for index, row in enumerate(rows):

        def ident(field: str, index: int = index) -> dict[str, Any]:
            return {"type": "style", "field": field, "row": index}

        body.append(
            html.Tr(
                [
                    html.Td(
                        [
                            html.Span(
                                className="etc-swatch", style={"color": row["color"]}
                            ),
                            row["Function"],
                        ]
                    ),
                    html.Td(
                        dcc.Input(
                            id=ident("label"),
                            value=row["label"],
                            placeholder="automatic",
                            type="text",
                            debounce=True,
                            className="etc-input",
                        )
                    ),
                    html.Td(
                        dcc.Input(
                            id=ident("color"),
                            value=row["color"],
                            type="text",
                            debounce=True,
                            className="etc-input",
                        )
                    ),
                    html.Td(
                        dcc.Dropdown(
                            id=ident("dash"),
                            options=dashes,
                            value=row["dash"],
                            clearable=False,
                            className="etc-dropdown",
                        )
                    ),
                    html.Td(
                        dcc.Input(
                            id=ident("width"),
                            value=f"{row['width']:g}",
                            type="text",
                            debounce=True,
                            className="etc-input",
                        )
                    ),
                    html.Td(
                        dcc.Checklist(
                            id=ident("shown"),
                            options=[{"label": "shown", "value": "on"}],
                            value=[] if row["hidden"] else ["on"],
                            className="etc-check",
                        )
                    ),
                ]
            )
        )
    head = html.Thead(
        html.Tr(
            [
                html.Th("Curve"),
                html.Th("Legend label"),
                html.Th("Colour (#rrggbb)"),
                html.Th("Line"),
                html.Th("Width in px"),
                html.Th("Shown"),
            ]
        )
    )
    return html.Table(
        [head, html.Tbody(body)],
        className="etc-table etc-table--controls etc-table--styles",
    )


def static_html(
    functions: Sequence[CostFunction],
    curve_settings: Any,
    attribution: Mapping[str, str] | None,
) -> str:
    """Text of the static explorer page of the selected functions."""
    with tempfile.TemporaryDirectory() as folder:
        path = write_static_explorer(
            functions,
            Path(folder) / "explorer.html",
            settings=curve_settings,
            attribution=attribution,
        )
        return path.read_text(encoding="utf-8")


def footer_children(info: Mapping[str, Any]) -> list[Any]:
    """Footer line: attribution of the catalog data, if any is loaded."""
    attribution = info.get("attribution")
    if not attribution:
        return ["No catalog data loaded."]
    parts: list[Any] = [f"Data: {attribution.get('attribution', '')} "]
    if attribution.get("license"):
        parts.append(f"License: {attribution['license']}. ")
    if attribution.get("url"):
        parts.append(html.A("Data table", href=attribution["url"], target="_blank"))
    return parts


# ----------------------------------------------------------------------
# Registration
# ----------------------------------------------------------------------


def register(app: Dash, given: CostFunctionRegistry | None = None) -> None:
    """Add the callbacks of the explorer to an app.

    :param app: App whose layout comes from ``layout.build_layout``.
    :param given: Registry of the source ``layout.GIVEN``; it is read only.
    """
    names = list(layout.SETTINGS)
    control_inputs = [Input(*layout.SETTINGS[name]) for name in names]
    control_states = [State(*layout.SETTINGS[name]) for name in names]
    n_controls = len(names)

    def catalog(source: str | None) -> tuple[CostFunctionRegistry, dict[str, Any]]:
        if source == layout.GIVEN and given is not None:
            return given, {
                "n_functions": len(given),
                "n_issues": 0,
                "sources": [],
                "attribution": None,
                "message": f"{len(given)} cost functions passed to the app.",
            }
        return state.load_catalog(source if source in state.CATALOG_SOURCES else "none")

    def registry(source: str | None, extra: Any) -> CostFunctionRegistry:
        return state.build_registry(catalog(source)[0], extra or [])

    def chosen(source: str | None, extra: Any, selected: Any) -> list[CostFunction]:
        reg = registry(source, extra)
        found = (reg.get(state.key_from_list(key)) for key in selected or [])
        return [function for function in found if function is not None]

    def control_values(args: Sequence[Any]) -> dict[str, Any]:
        return dict(zip(names, args))

    # -- tabs and the quantity switch -----------------------------------

    def add_tab_callback(group: str) -> None:
        keys = list(layout.TAB_GROUPS[group])

        @app.callback(
            Output(f"{group}-tab", "data"),
            *[Output(f"{group}-tab-{key}", "className") for key in keys],
            *[Output(f"{group}-panel-{key}", "hidden") for key in keys],
            *[Input(f"{group}-tab-{key}", "n_clicks") for key in keys],
            prevent_initial_call=True,
        )
        def switch_tab(*_clicks: Any) -> tuple[Any, ...]:
            active = str(ctx.triggered_id).rsplit("-tab-", 1)[-1]
            return (
                active,
                *[layout.tab_class(key == active) for key in keys],
                *[key != active for key in keys],
            )

    for group in layout.TAB_GROUPS:
        add_tab_callback(group)

    quantity_id = layout.SETTINGS["quantity"][0]
    probe_id = layout.SETTINGS["probe_size"][0]

    @app.callback(
        Output(quantity_id, "data"),
        *[Input(f"quantity-{key}", "n_clicks") for key in layout.QUANTITY_LABELS],
        prevent_initial_call=True,
    )
    def choose_quantity(*_clicks: Any) -> str:
        return str(ctx.triggered_id).split("-", 1)[1]

    @app.callback(
        *[Output(f"quantity-{key}", "className") for key in layout.QUANTITY_LABELS],
        Input(quantity_id, "data"),
    )
    def show_quantity(quantity: str) -> tuple[str, ...]:
        return tuple(
            layout.segment_class(key == quantity) for key in layout.QUANTITY_LABELS
        )

    # -- data ------------------------------------------------------------

    @app.callback(
        Output("status", "children"),
        Output("footer", "children"),
        Input("source", "value"),
    )
    def show_status(source: str) -> tuple[str, list[Any]]:
        info = catalog(source)[1]
        return info["message"], footer_children(info)

    @app.callback(
        Output("extra", "data"),
        Output("data-note", "children"),
        Output("fit-report", "data"),
        Output("fit-note", "children"),
        Output("added", "data"),
        Input("upload-functions", "contents"),
        Input("remove-added", "n_clicks"),
        Input("fit-run", "n_clicks"),
        Input("calibrate-run", "n_clicks"),
        State("upload-functions", "filename"),
        State("source", "value"),
        State("extra", "data"),
        State("fit-points", "value"),
        State("fit-kind", "value"),
        State("fit-basis", "value"),
        State("fit-name", "value"),
        State("fit-type", "value"),
        State("fit-unit", "value"),
        State("fit-year", "value"),
        State("calibrate-function", "value"),
        State("calibrate-method", "value"),
        State("added", "data"),
        prevent_initial_call=True,
    )
    def edit_functions(
        contents: Any,
        _remove: Any,
        _fit: Any,
        _calibrate: Any,
        filename: str,
        source: str,
        extra: Any,
        points: str,
        kind: str,
        basis: str,
        name: str,
        technology_type: str,
        unit: str,
        year: str,
        calibrate_key: Any,
        method: str,
        added: Any,
    ) -> tuple[Any, ...]:
        base = catalog(source)[0]
        count = ((added or {}).get("count") or 0) + 1
        trigger = ctx.triggered_id

        def add(new: dict, note: str) -> tuple[Any, str, Any]:
            store, message = state.add_session_functions(base, extra, [new])
            if len(store) == len(extra or []):
                return no_update, f"{note} {message}", no_update
            last = state.function_from_dict(store[-1])
            mark = {"key": state.key_to_list(last.key), "count": count}
            return store, f"{note} Added as '{last.name}'.", mark

        if trigger == "upload-functions":
            if not contents:
                return (no_update,) * 5
            new, message = state.read_upload(filename, contents)
            if not new:
                return no_update, message, no_update, no_update, no_update
            store, added_message = state.add_session_functions(base, extra, new)
            return store, f"{message} {added_message}", no_update, no_update, no_update
        if trigger == "remove-added":
            return [], "Added functions removed.", no_update, no_update, no_update
        if trigger == "fit-run":
            meta = {
                "technology": name,
                "technology_type": technology_type,
                "size_unit": unit,
                "investment_year": year,
            }
            new_function, report = state.run_fit(points, kind, basis, meta)
            if new_function is None:
                return no_update, no_update, report, report["message"], no_update
            store, note, mark = add(new_function, report["message"])
            return store, no_update, report, note, mark
        if trigger == "calibrate-run":
            sizes, costs, problem = state.parse_points(points)
            if problem is not None:
                return no_update, no_update, no_update, problem, no_update
            if not calibrate_key:
                note = "Choose the selected function to calibrate."
                return no_update, no_update, no_update, note, no_update
            original = registry(source, extra).get(
                state.key_from_list(json.loads(calibrate_key))
            )
            if original is None:
                note = "The function to calibrate is no longer available."
                return no_update, no_update, no_update, note, no_update
            new_function, message = state.run_calibration(
                state.function_to_dict(original), sizes[0], costs[0], method
            )
            if new_function is None:
                return no_update, no_update, no_update, message, no_update
            store, note, mark = add(new_function, message)
            return store, no_update, no_update, note, mark
        return (no_update,) * 5

    # -- selection -------------------------------------------------------

    @app.callback(
        Output("rows", "data"),
        Input({"type": "row-field", "field": ALL, "index": ALL}, "value"),
        Input({"type": "row-remove", "index": ALL}, "n_clicks"),
        Input("add-row", "n_clicks"),
        Input("add-type", "n_clicks"),
        Input("remove-all", "n_clicks"),
        Input("added", "data"),
        State({"type": "row-field", "field": ALL, "index": ALL}, "id"),
        State("rows", "data"),
        State("type-choice", "value"),
        State("source", "value"),
        State("extra", "data"),
        prevent_initial_call=True,
    )
    def edit_rows(
        values: list[Any],
        _removes: Any,
        _add: Any,
        _add_type: Any,
        _remove_all: Any,
        added: Any,
        idents: list[dict],
        rows: Any,
        type_choice: str,
        source: str,
        extra: Any,
    ) -> Any:
        actions = []
        for item in ctx.triggered:
            ident = ctx.triggered_prop_ids.get(item["prop_id"])
            if isinstance(ident, Mapping) and ident.get("type") == "row-field":
                continue
            if isinstance(ident, Mapping) and not item["value"]:
                continue  # a drawn "Remove" button, not a click
            actions.append(ident)
        new = update_rows(
            registry(source, extra),
            rows,
            list(zip(idents, values)),
            actions,
            type_choice,
            added,
        )
        return no_update if new is None else new

    @app.callback(
        Output("selection-rows", "children"),
        Output("type-choice", "options"),
        Input("rows", "data"),
        Input("source", "value"),
        Input("extra", "data"),
    )
    def show_rows(rows: Any, source: str, extra: Any) -> tuple[Any, Any]:
        reg = registry(source, extra)
        types = state.row_options(reg, state.empty_row())["technology_type"]
        return selection_rows(reg, rows or [state.empty_row()]), types

    # -- plot ------------------------------------------------------------

    @app.callback(
        Output("main-graph", "figure"),
        Output("plot-note", "children"),
        Output("plot-messages", "children"),
        Output("plot-messages", "hidden"),
        Output("selection-note", "children"),
        Output("selection-note", "className"),
        Output(layout.SETTINGS["size_unit"][0], "options"),
        Output("uncertainty-note", "children"),
        Output("selected", "data"),
        Input("rows", "data"),
        Input("source", "value"),
        Input("extra", "data"),
        Input("styles", "data"),
        Input("price-file", "data"),
        *control_inputs,
    )
    def show_plot(
        rows: Any, source: str, extra: Any, styles: Any, rates: Any, *args: Any
    ) -> tuple[Any, ...]:
        result = render(
            registry(source, extra), rows, control_values(args), styles, rates
        )
        functions = result["functions"]
        units = [
            {"label": f"{unit} ({count})", "value": unit}
            for unit, count in sorted(result["units"].items())
        ]
        if result["notes"]:
            hidden = len(result["notes"])
            note = (
                f"{len(functions)} selected, {hidden} of them not shown "
                "(another size unit than the plot, or a size range outside "
                "the chosen sizes)."
            )
            note_class = "etc-note etc-note--warning"
        elif functions:
            note = f"{len(functions)} function{'' if len(functions) == 1 else 's'} selected."
            note_class = "etc-note"
        else:
            note = "Add a row and choose a technology to plot its cost."
            note_class = "etc-note"
        messages = " ".join(result["messages"])
        return (
            result["figure"],
            result["plot_note"],
            messages,
            not messages,
            note,
            note_class,
            units,
            result["band_note"],
            [state.key_to_list(function.key) for function in functions],
        )

    # -- details, probe, styles -------------------------------------------

    @app.callback(
        Output("details-table", "children"),
        Output("calibrate-function", "options"),
        Input("selected", "data"),
        Input("source", "value"),
        Input("extra", "data"),
    )
    def show_details(selected: Any, source: str, extra: Any) -> tuple[Any, Any]:
        functions = chosen(source, extra, selected)
        # a dropdown value must be text or a number: the key as JSON text
        options = [
            {
                "label": state.function_label(f),
                "value": json.dumps(state.key_to_list(f.key)),
            }
            for f in functions
        ]
        table = frame_table(
            state.details_table(functions), "Select functions to see their data."
        )
        return table, options

    @app.callback(
        Output(probe_id, "data"),
        Input("probe-show", "n_clicks"),
        Input("probe-input", "n_submit"),
        State("probe-input", "value"),
        prevent_initial_call=True,
    )
    def set_probe(_clicks: Any, _submit: Any, size: Any) -> Any:
        return size or None

    @app.callback(
        Output("probe-table", "children"),
        Input("selected", "data"),
        Input("source", "value"),
        Input("extra", "data"),
        Input("price-file", "data"),
        *control_inputs,
    )
    def show_probe(
        selected: Any, source: str, extra: Any, rates: Any, *args: Any
    ) -> Any:
        values = control_values(args)
        if not values.get("probe_size"):
            return html.P(
                "Enter a size to compare the selected functions at it.",
                className="etc-note etc-note--pad",
            )
        curve_settings, _, _ = state.settings_from_controls(values, rates)
        functions = chosen(source, extra, selected)
        try:
            frame = state.probe_table(functions, values["probe_size"], curve_settings)
        except ValueError as error:
            return html.P(
                f"The cost could not be computed: {error}",
                className="etc-note etc-note--error",
            )
        return frame_table(frame, "Select functions and enter a positive size.")

    @app.callback(
        Output("style-table", "children"),
        Input("selected", "data"),
        Input("styles", "data"),
        Input("source", "value"),
        Input("extra", "data"),
    )
    def show_styles(selected: Any, styles: Any, source: str, extra: Any) -> Any:
        return style_rows(chosen(source, extra, selected), styles or {})

    @app.callback(
        Output("styles", "data"),
        Input({"type": "style", "field": ALL, "row": ALL}, "value"),
        State({"type": "style", "field": ALL, "row": ALL}, "id"),
        State("styles", "data"),
        State("selected", "data"),
        State("source", "value"),
        State("extra", "data"),
        prevent_initial_call=True,
    )
    def edit_styles(
        values: list[Any],
        idents: list[dict],
        styles: Any,
        selected: Any,
        source: str,
        extra: Any,
    ) -> Any:
        new = update_styles(
            chosen(source, extra, selected), styles, list(zip(idents, values))
        )
        return no_update if new is None else new

    # -- prices ------------------------------------------------------------

    @app.callback(
        Output("price-file", "data"),
        Output("price-file-note", "children"),
        Input("upload-index", "contents"),
        State("upload-index", "filename"),
        prevent_initial_call=True,
    )
    def read_index(contents: Any, filename: str) -> tuple[Any, str]:
        rates, message = state.read_price_index_upload(filename, contents)
        return (no_update if rates is None else rates), message

    @app.callback(
        Output("price-graph", "figure"),
        Output("price-note", "children"),
        Input("control-tab", "data"),
        Input("selected", "data"),
        Input("source", "value"),
        Input("extra", "data"),
        Input("price-file", "data"),
        *control_inputs,
    )
    def show_prices(
        tab: str, selected: Any, source: str, extra: Any, rates: Any, *args: Any
    ) -> tuple[Any, Any]:
        if tab != "prices":
            return no_update, no_update  # a hidden graph would get a wrong width
        values = control_values(args)
        functions = chosen(source, extra, selected)
        curve_settings, plot_settings, _ = state.settings_from_controls(values, rates)
        used, named = state.build_price_indices(values, rates)
        marks = sorted({int(f.price_year) for f in functions if f.price_year})
        target = curve_settings.target_year
        if target is not None:
            marks.append(target)
        last = max(used.rates) if used.rates else None
        figure = plot_price_index(
            named,
            base_year=target if target is not None else (min(marks) if marks else None),
            start_year=min(marks) - PRICE_PREVIEW_YEARS if marks else None,
            end_year=max([*marks, *([last] if last else [])]) if marks else None,
            mark_years=marks,
            font_size=11,
        )
        figure.update_layout(autosize=True)
        note = state.price_factor_summary(
            functions, curve_settings, state.comparison_index(values, rates)
        )
        if target is not None and marks:
            missing = [
                year
                for year in range(min(marks) + 1, max(marks) + 1)
                if year not in used.rates
            ]
            if missing:
                note += (
                    " The price index has no rate for "
                    f"{', '.join(map(str, missing))}; counted as 0 %."
                )
        return figure, note

    # -- fit preview -------------------------------------------------------

    @app.callback(
        Output("fit-graph", "figure"),
        Input("details-tab", "data"),
        Input("fit-report", "data"),
    )
    def show_fit(tab: str, report: Any) -> Any:
        if tab != "fit" or not report or not report.get("form"):
            return no_update
        figure = state.fit_figure(report)
        # the note beside the graph names the form and the fit quality
        figure.update_layout(
            autosize=True,
            title=None,
            showlegend=False,
            font={"size": 11},
            margin={"l": 60, "r": 10, "t": 10, "b": 40},
        )
        return figure

    # -- export and session -------------------------------------------------

    @app.callback(
        Output("download", "data"),
        Output("export-note", "children"),
        Input("export-csv", "n_clicks"),
        Input("export-xlsx", "n_clicks"),
        Input("export-html", "n_clicks"),
        Input("export-session", "n_clicks"),
        State("rows", "data"),
        State("source", "value"),
        State("extra", "data"),
        State("styles", "data"),
        State("price-file", "data"),
        *control_states,
        prevent_initial_call=True,
    )
    def export(
        _csv: Any,
        _xlsx: Any,
        _html: Any,
        _session: Any,
        rows: Any,
        source: str,
        extra: Any,
        styles: Any,
        rates: Any,
        *args: Any,
    ) -> tuple[Any, str]:
        values = control_values(args)
        trigger = ctx.triggered_id
        if trigger == "export-session":
            stored = {name: layout.from_component(name, values[name]) for name in names}
            text = state.session_to_json(rows or [], stored, styles or {}, extra or [])
            data = {
                "content": text,
                "filename": "explorer_session.json",
                "type": "application/json",
            }
            return data, "Session saved."
        result = render(registry(source, extra), rows, values, styles, rates)
        functions = result["functions"]
        if not functions:
            return no_update, "Select functions first; there is nothing to export."
        info = catalog(source)[1]
        if trigger == "export-csv":
            text = "﻿" + state.csv_download(result["curves"])
            data = {"content": text, "filename": "cost_curves.csv", "type": "text/csv"}
            return data, f"CSV with {len(result['curves'])} curves."
        if trigger == "export-xlsx":
            content, message = state.excel_download(
                functions, result["curve_settings"], info
            )
            if content is None:
                return no_update, message
            workbook: dict[str, Any] = {
                "content": base64.b64encode(content).decode("ascii"),
                "filename": "cost_functions.xlsx",
                "base64": True,
            }
            return workbook, message
        if trigger == "export-html":
            catalog_sources = set(info.get("sources") or [])
            from_catalog = any(f.source in catalog_sources for f in functions)
            text = static_html(
                functions,
                result["curve_settings"],
                info.get("attribution") if from_catalog else None,
            )
            data = {
                "content": text,
                "filename": "cost_function_explorer.html",
                "type": "text/html",
            }
            return data, f"Page with {len(functions)} cost functions."
        return no_update, no_update

    session_outputs = [
        Output(*layout.SETTINGS[name], allow_duplicate=name in layout.STORED)
        for name in names
    ]

    @app.callback(
        Output("rows", "data", allow_duplicate=True),
        Output("styles", "data", allow_duplicate=True),
        Output("extra", "data", allow_duplicate=True),
        Output("probe-input", "value"),
        Output("session-note", "children"),
        *session_outputs,
        Input("session-upload", "contents"),
        prevent_initial_call=True,
    )
    def load_session(contents: Any) -> tuple[Any, ...]:
        unchanged = (no_update,) * (4 + n_controls)
        if not contents:
            return (*unchanged[:4], no_update, *unchanged[4:])
        try:
            text = base64.b64decode(str(contents).split(",", 1)[-1]).decode("utf-8-sig")
        except ValueError:
            return (*unchanged[:4], "The file could not be read.", *unchanged[4:])
        rows, controls, styles, functions, message = state.session_from_json(text)
        defaults: tuple[Any, ...] = ([state.empty_row()], state.CONTROLS, {}, [])
        if message is not None and (rows, controls, styles, functions) == defaults:
            # not a session file: keep the current session
            return (*unchanged[:4], message, *unchanged[4:])
        note = message or "Session loaded."
        probe = controls.get("probe_size")
        return (
            rows,
            styles,
            functions,
            "" if probe is None else str(probe),
            note,
            *[layout.to_component(name, controls[name]) for name in names],
        )
