"""Callbacks of the cost function explorer.

Every callback reads its inputs, calls functions of ``state``, ``costs.viz``
or ``costs.export`` and returns component properties; no cost is computed
here. One callback owns each output. The stores ``rows``, ``styles``,
``extra`` and the stored controls are also written when a session file is
loaded (``allow_duplicate``); the session sets the origin checklist, whose
callback owns the store ``origins``.

Each request builds the collection of the session from the ticked catalog
origins (store ``origins``), the registry passed to the app and the added
functions (store ``extra``), see ``state.build_collection``.

Callbacks of components that are inserted by another callback (selection
rows, curve style rows, "Remove" buttons of origins) are idempotent or
ignore the call of a drawn button: called with the values that are already
stored they return ``no_update``, because the browser calls them again
whenever the components are drawn.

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
from typing import Any, TypeAlias

import pandas as pd
from dash import ALL, Dash, Input, Output, State, ctx, dcc, html, no_update

from energy_technology_catalogs.costs import (
    CostFunction,
    CostFunctionCollection,
    CostFunctionRegistry,
    FunctionRef,
)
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

Items: TypeAlias = Sequence[tuple[FunctionRef, CostFunction]]


# ----------------------------------------------------------------------
# Plain functions (tested without a browser)
# ----------------------------------------------------------------------


def render(
    collection: CostFunctionCollection,
    rows: Sequence[Mapping[str, Any]] | None,
    values: Mapping[str, Any],
    styles: Mapping[str, Mapping[str, Any]] | None = None,
    file_rates: Mapping[Any, float] | None = None,
) -> dict[str, Any]:
    """Everything the screen shows for a selection and the control values.

    :param collection: Functions to choose from, by origin.
    :param rows: Selection rows.
    :param values: Control values by id of ``state.CONTROLS`` as the
        components hold them.
    :param styles: Curve style overrides; those of functions that are not
        in ``collection`` are ignored.
    :param file_rates: Rates of an uploaded price index.
    :return: Dict with ``items`` (selected references and functions),
        ``refs``, ``functions``, ``labels`` (display text by origin name),
        ``several_origins`` (the selection spans more than one origin),
        ``curves`` (plotted), ``figure``, ``curve_settings``,
        ``plot_settings``, ``units`` (number of selected functions by size
        unit), ``notes`` (functions not shown), ``messages`` (rejected
        control values) and the texts ``plot_note`` and ``band_note``.
    """
    items = state.selected_functions(collection, rows or [])
    refs = [ref for ref, _ in items]
    functions = [function for _, function in items]
    names = [ref.origin for ref in refs]
    labels = state.origin_labels(collection)
    curve_settings, plot_settings, messages = state.settings_from_controls(
        values, file_rates, styles, collection.refs()
    )
    units = Counter(function.size_unit for function in functions)
    if curve_settings.size_unit not in units:
        curve_settings = replace(curve_settings, size_unit=None)
    try:
        curves, notes = compute_curves(functions, curve_settings, origins=names)
    except ValueError as error:
        curves, notes = [], []
        messages.append(f"The curves could not be computed: {error}")
    plot_settings = replace(
        plot_settings,
        legend_fields=legend_fields(functions, names),
        origin_labels=labels,
    )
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
        "items": items,
        "refs": refs,
        "functions": functions,
        "labels": labels,
        "several_origins": len(set(names)) > 1,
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


def legend_fields(
    functions: Sequence[CostFunction], origins: Sequence[str] = ()
) -> tuple[str, ...]:
    """Fields that tell the selected functions apart in the legend.

    :param functions: Selected functions.
    :param origins: Origin name of each function.
    :return: The fields of technology, source and investment year whose
        value differs between the functions, followed by ``"origin"`` if
        the functions come from more than one origin; technology and year
        if nothing differs (one function), technology and origin if only the
        origin differs.
    """
    fields = ("technology", "source", "investment_year")
    varying = tuple(
        field
        for field in fields
        if len({getattr(function, field) for function in functions}) > 1
    )
    if len(set(origins)) > 1:
        return (*(varying or ("technology",)), "origin")
    return varying or ("technology", "investment_year")


def update_rows(
    collection: CostFunctionCollection,
    rows: Sequence[Mapping[str, Any]] | None,
    fields: Sequence[tuple[Mapping[str, Any], Any]],
    actions: Sequence[Any] = (),
    type_choice: str | None = None,
    added: Mapping[str, Any] | None = None,
) -> list[dict] | None:
    """Selection rows after an edit, or None if nothing changed.

    :param collection: Functions to choose from.
    :param rows: Stored rows.
    :param fields: Id (``index``, ``field``) and value of every dropdown of
        the rendered rows.
    :param actions: Ids of the buttons that were clicked: ``"add-row"``,
        ``"add-type"``, ``"remove-all"``, ``{"type": "row-remove", "index":
        i}`` or ``"added"`` (a function was fitted or calibrated).
    :param type_choice: Technology type of "Add type".
    :param added: ``{"ref": [origin, technology, source, year]}`` of the
        function to select for ``"added"``.
    :return: New rows, or None if they equal ``rows`` (the callback then
        returns ``no_update``; the browser calls it for every drawn row).
        Values that are no longer among the options (e.g. of a removed
        origin) are dropped.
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
        elif action == "added" and added and added.get("ref"):
            ref = state.ref_from_list(added["ref"])
            if ref not in state.resolve_selection(collection, new):
                row = {
                    **state.empty_row(),
                    "technology": ref.key.technology,
                    "origin": ref.origin,
                    "source": ref.key.source,
                    "investment_year": ref.key.investment_year,
                }
                blank = len(new) == 1 and new[0] == state.empty_row()
                new = [row] if blank else state.add_row(new, row)
        elif isinstance(action, Mapping) and action.get("type") == "row-remove":
            new = state.remove_row(new, int(action["index"]))
    new = [state.clean_row(collection, row) for row in new]
    return None if new == old else new


def update_styles(
    items: Items,
    overrides: Mapping[str, Mapping[str, Any]] | None,
    fields: Sequence[tuple[Mapping[str, Any], Any]],
) -> dict | None:
    """Curve style overrides after an edit in the table, or None.

    :param items: Selected references and functions in the order of the
        table rows.
    :param overrides: Stored overrides.
    :param fields: Id (``row``, ``field``) and value of every control of the
        rendered table.
    :return: New overrides, or None if no value differs from the table.
    """
    old = {name: dict(style) for name, style in (overrides or {}).items()}
    new = old
    current = state.style_table(items, old)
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
        new = state.apply_style_edit(new, shown["ref"], field, value)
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
    collection: CostFunctionCollection, rows: Sequence[Mapping[str, Any]]
) -> list[Any]:
    """Selection rows: technology, count and "Remove"; origin, source, year."""
    result = []
    for index, row in enumerate(rows):
        row = state.clean_row(collection, row)
        options = state.row_options(collection, row)
        found = len(state.resolve_selection(collection, [row]))
        type_value = _first(row.get("technology_type"))
        all_of = "Technology"
        if type_value:
            labels = {o["value"]: o["label"] for o in options["technology_type"]}
            all_of = f"All: {labels.get(type_value, type_value)}"
        placeholders = {
            "technology": all_of,
            "origin": "All origins",
            "source": "All sources",
            "investment_year": "All years",
        }

        def dropdown(field: str, span: int, index: int = index, row: Any = row) -> Any:
            return html.Div(
                dcc.Dropdown(
                    id={"type": "row-field", "field": field, "index": index},
                    options=options[field],
                    value=_first(row.get(field)),
                    placeholder=placeholders[field],
                    className="etc-dropdown",
                ),
                className=f"etc-field etc-field--{span}",
            )

        cells = [
            dropdown("technology", 8),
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
            ),
            dropdown("origin", 4),
            dropdown("source", 4),
            dropdown("investment_year", 4),
        ]
        result.append(html.Div(cells, className="etc-form etc-row"))
    return result


def style_rows(
    items: Items,
    overrides: Mapping[str, Mapping[str, Any]],
    origin_labels: Mapping[str, str] | None = None,
) -> Any:
    """Curve style table: one row of controls per selected function.

    A first column names the origin when the functions come from more than
    one origin.
    """
    rows = state.style_table(items, overrides, origin_labels)
    if not rows:
        return html.P(
            "Select functions to edit their curve styles.",
            className="etc-note etc-note--pad",
        )
    several = len({ref.origin for ref, _ in items}) > 1
    dashes = [{"label": name, "value": name} for name in state.DASH_NAMES]
    body = []
    for index, row in enumerate(rows):

        def ident(field: str, index: int = index) -> dict[str, Any]:
            return {"type": "style", "field": field, "row": index}

        origin = (
            [html.Td(row["origin"], title=row["origin"], className="etc-cell-wrap")]
            if several
            else []
        )
        body.append(
            html.Tr(
                [
                    *origin,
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
    heads = ["Curve", "Legend label", "Colour (#rrggbb)", "Line", "Width in px"]
    head = html.Thead(
        html.Tr(
            [html.Th(text) for text in (["Origin"] if several else []) + heads]
            + [html.Th("Shown")]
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
    origins: Sequence[str] | None = None,
) -> str:
    """Text of the static explorer page of the selected functions.

    :param functions: Selected functions.
    :param curve_settings: Curve settings of the page.
    :param attribution: Attribution of the data, or None.
    :param origins: Display text of the origin of each function.
    :return: HTML text.
    """
    with tempfile.TemporaryDirectory() as folder:
        path = write_static_explorer(
            functions,
            Path(folder) / "explorer.html",
            settings=curve_settings,
            attribution=attribution,
            origins=origins,
        )
        return path.read_text(encoding="utf-8")


def _one_attribution(
    attributions: Sequence[Mapping[str, str]],
) -> Mapping[str, str] | None:
    """One attribution for the static page from those of several origins."""
    if not attributions:
        return None
    if len(attributions) == 1:
        return attributions[0]
    return {
        "attribution": " ".join(state.attribution_text(a) for a in attributions),
        "url": attributions[0].get("url", ""),
    }


def footer_children(attributions: Sequence[Mapping[str, str]]) -> list[Any]:
    """Footer line: attribution of the data origins that hold functions."""
    if not attributions:
        return ["No catalog data loaded."]
    parts: list[Any] = []
    for attribution in attributions:
        parts.append(f"Data: {attribution.get('attribution', '')} ")
        if attribution.get("license"):
            parts.append(f"License: {attribution['license']}. ")
        if attribution.get("url"):
            parts.append(html.A("Data table", href=attribution["url"], target="_blank"))
            parts.append(" ")
    if isinstance(parts[-1], str):
        parts[-1] = parts[-1].rstrip() + " "
    return parts


def footer_title(attributions: Sequence[Mapping[str, str]]) -> str:
    """Full text of the footer for its ``title`` (the line may be cut)."""
    if not attributions:
        return "No catalog data loaded."
    texts = []
    for attribution in attributions:
        text = f"Data: {state.attribution_text(attribution)}"
        if attribution.get("url"):
            text += f" {attribution['url']}"
        texts.append(text)
    return " ".join(texts)


def origin_table(collection: CostFunctionCollection) -> Any:
    """Table of the loaded origins with "Remove" for files and the session.

    Each origin takes two lines: its label, number of functions, number of
    conversion notes and "Remove"; below them the state text.
    """
    status = state.origin_status(collection)
    if not status:
        return html.P(
            "No data loaded: tick a catalog, upload a file or fit a function.",
            className="etc-note etc-note--pad",
        )
    head = html.Thead(
        html.Tr(
            [
                html.Th("Origin"),
                html.Th("Functions", className="etc-number"),
                html.Th("Notes", className="etc-number", title="Conversion notes"),
                html.Th(""),
            ]
        )
    )
    body = []
    for row in status:
        action: Any = ""
        if row["kind"] in ("file", "session"):
            action = html.Button(
                "Remove",
                id={"type": "origin-remove", "origin": row["name"]},
                className="etc-button etc-button--plain",
                type="button",
            )
        state_text = ("Not loaded: " if row["failed"] else "") + row["message"]
        body.append(
            html.Tr(
                [
                    html.Td(row["label"], title=row["label"]),
                    html.Td(str(row["n_functions"]), className="etc-number"),
                    html.Td(str(row["n_issues"]), className="etc-number"),
                    html.Td(action),
                ],
                className="etc-origin",
            )
        )
        body.append(
            html.Tr(
                html.Td(state_text, colSpan=4, className="etc-note"),
                className="etc-origin-state",
            )
        )
    return html.Table(
        [head, html.Tbody(body)], className="etc-table etc-table--origins"
    )


def data_overview(collection: CostFunctionCollection) -> dict[str, Any]:
    """Header status, footer, origin table and comparison note.

    :param collection: Collection of the session.
    :return: Dict with ``status`` (text), ``footer`` (children),
        ``footer_title`` (text), ``table`` (component) and ``comparison``
        (text).
    """
    found = state.attributions(collection)
    return {
        "status": state.status_text(collection),
        "footer": footer_children(found),
        "footer_title": footer_title(found),
        "table": origin_table(collection),
        "comparison": state.comparison_note(collection),
    }


def _refs(selected: Any) -> list[FunctionRef]:
    """References of the store ``selected``; unreadable entries are skipped."""
    refs = []
    for value in selected or []:
        try:
            refs.append(state.ref_from_list(value))
        except (TypeError, ValueError):
            continue
    return refs


def _origin_texts(items: Items, labels: Mapping[str, str]) -> list[str] | None:
    """Origin display text per item if the items span several origins."""
    if len({ref.origin for ref, _ in items}) <= 1:
        return None
    return [labels.get(ref.origin, ref.origin) for ref, _ in items]


def _clicked(pattern: str) -> Any:
    """Id of the clicked pattern-matching button of a type, or None.

    Drawing such a button calls the callback with ``n_clicks`` None; that
    call is no click.
    """
    for item in ctx.triggered:
        ident = ctx.triggered_prop_ids.get(item["prop_id"])
        if isinstance(ident, Mapping) and ident.get("type") == pattern:
            if item["value"]:
                return ident
    return None


# ----------------------------------------------------------------------
# Registration
# ----------------------------------------------------------------------


def register(app: Dash, given: CostFunctionRegistry | None = None) -> None:
    """Add the callbacks of the explorer to an app.

    :param app: App whose layout comes from ``layout.build_layout``.
    :param given: Registry of the origin ``state.GIVEN_ORIGIN``; it is read
        only.
    """
    names = list(layout.SETTINGS)
    control_inputs = [Input(*layout.SETTINGS[name]) for name in names]
    control_states = [State(*layout.SETTINGS[name]) for name in names]
    n_controls = len(names)

    def collection(origins: Any, extra: Any) -> CostFunctionCollection:
        return state.build_collection(origins or [], extra or [], given)

    def chosen(coll: CostFunctionCollection, selected: Any) -> Items:
        return state.chosen_functions(coll, _refs(selected))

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
        Output("origins", "data"),
        Input("origin-checklist", "value"),
        prevent_initial_call=True,
    )
    def choose_origins(ticked: Any) -> list[str]:
        return [name for name in state.CATALOG_ORIGINS if name in (ticked or [])]

    @app.callback(
        Output("status", "children"),
        Output("footer", "children"),
        Output("footer", "title"),
        Output("origin-table", "children"),
        Output("comparison-note", "children"),
        Input("origins", "data"),
        Input("extra", "data"),
    )
    def show_data(origins: Any, extra: Any) -> tuple[Any, ...]:
        view = data_overview(collection(origins, extra))
        return (
            view["status"],
            view["footer"],
            view["footer_title"],
            view["table"],
            view["comparison"],
        )

    @app.callback(
        Output("extra", "data"),
        Output("data-note", "children"),
        Output("fit-report", "data"),
        Output("fit-note", "children"),
        Output("added", "data"),
        Input("upload-functions", "contents"),
        Input({"type": "origin-remove", "origin": ALL}, "n_clicks"),
        Input("fit-run", "n_clicks"),
        Input("calibrate-run", "n_clicks"),
        State("upload-functions", "filename"),
        State("origins", "data"),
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
        origins: Any,
        extra: Any,
        points: str,
        kind: str,
        basis: str,
        name: str,
        technology_type: str,
        unit: str,
        year: str,
        calibrate_ref: Any,
        method: str,
        added: Any,
    ) -> tuple[Any, ...]:
        coll = collection(origins, extra)
        count = ((added or {}).get("count") or 0) + 1
        trigger = ctx.triggered_id

        def add(new: dict, note: str) -> tuple[Any, str, Any]:
            store, message = state.add_session_functions(
                coll, extra, [new], state.SESSION_ORIGIN, state.SESSION_LABEL
            )
            if len(store) == len(extra or []):
                return no_update, f"{note} {message}", no_update
            last = state.function_from_dict(store[-1]["function"])
            ref = FunctionRef(state.SESSION_ORIGIN, last.key)
            mark = {"ref": state.ref_to_list(ref), "count": count}
            return store, f"{note} Added as '{last.name}'.", mark

        if isinstance(trigger, Mapping) and trigger.get("type") == "origin-remove":
            clicked = _clicked("origin-remove")
            if clicked is None:
                return (no_update,) * 5  # the buttons were drawn, not clicked
            origin = str(clicked["origin"])
            store = state.remove_origin_functions(extra, origin)
            removed = len(extra or []) - len(store)
            if not removed:
                return (no_update,) * 5
            label = state.origin_labels(coll).get(origin, origin)
            note = f"Removed '{label}' with {removed} cost functions."
            return store, note, no_update, no_update, no_update
        if trigger == "upload-functions":
            if not contents:
                return (no_update,) * 5
            new, message = state.read_upload(filename, contents)
            if not new:
                return no_update, message, no_update, no_update, no_update
            origin, label = state.upload_origin(extra, filename)
            store, added_message = state.add_session_functions(
                coll, extra, new, origin, label
            )
            note = f"{message} {added_message} Listed as origin '{label}'."
            return store, note, no_update, no_update, no_update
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
            if not calibrate_ref:
                note = "Choose the selected function to calibrate."
                return no_update, no_update, no_update, note, no_update
            try:
                original = coll.get(state.ref_from_list(json.loads(calibrate_ref)))
            except (TypeError, ValueError):
                original = None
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
        State("origins", "data"),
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
        origins: Any,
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
            collection(origins, extra),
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
        Input("origins", "data"),
        Input("extra", "data"),
    )
    def show_rows(rows: Any, origins: Any, extra: Any) -> tuple[Any, Any]:
        coll = collection(origins, extra)
        types = state.row_options(coll, state.empty_row())["technology_type"]
        return selection_rows(coll, rows or [state.empty_row()]), types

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
        Input("origins", "data"),
        Input("extra", "data"),
        Input("styles", "data"),
        Input("price-file", "data"),
        *control_inputs,
    )
    def show_plot(
        rows: Any, origins: Any, extra: Any, styles: Any, rates: Any, *args: Any
    ) -> tuple[Any, ...]:
        result = render(
            collection(origins, extra), rows, control_values(args), styles, rates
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
            [state.ref_to_list(ref) for ref in result["refs"]],
        )

    # -- details, probe, styles -------------------------------------------

    @app.callback(
        Output("details-table", "children"),
        Output("calibrate-function", "options"),
        Input("selected", "data"),
        Input("origins", "data"),
        Input("extra", "data"),
    )
    def show_details(selected: Any, origins: Any, extra: Any) -> tuple[Any, Any]:
        coll = collection(origins, extra)
        items = chosen(coll, selected)
        texts = _origin_texts(items, state.origin_labels(coll))
        # a dropdown value must be text or a number: the ref as JSON text
        options = [
            {
                "label": state.function_label(f)
                + ("" if texts is None else f" [{texts[i]}]"),
                "value": json.dumps(state.ref_to_list(ref)),
            }
            for i, (ref, f) in enumerate(items)
        ]
        table = frame_table(
            state.details_table([f for _, f in items], texts),
            "Select functions to see their data.",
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
        Input("origins", "data"),
        Input("extra", "data"),
        Input("price-file", "data"),
        *control_inputs,
    )
    def show_probe(
        selected: Any, origins: Any, extra: Any, rates: Any, *args: Any
    ) -> Any:
        values = control_values(args)
        if not values.get("probe_size"):
            return html.P(
                "Enter a size to compare the selected functions at it.",
                className="etc-note etc-note--pad",
            )
        curve_settings, _, _ = state.settings_from_controls(values, rates)
        coll = collection(origins, extra)
        items = chosen(coll, selected)
        try:
            frame = state.probe_table(
                [f for _, f in items],
                values["probe_size"],
                curve_settings,
                _origin_texts(items, state.origin_labels(coll)),
            )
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
        Input("origins", "data"),
        Input("extra", "data"),
    )
    def show_styles(selected: Any, styles: Any, origins: Any, extra: Any) -> Any:
        coll = collection(origins, extra)
        return style_rows(
            chosen(coll, selected), styles or {}, state.origin_labels(coll)
        )

    @app.callback(
        Output("styles", "data"),
        Input({"type": "style", "field": ALL, "row": ALL}, "value"),
        State({"type": "style", "field": ALL, "row": ALL}, "id"),
        State("styles", "data"),
        State("selected", "data"),
        State("origins", "data"),
        State("extra", "data"),
        prevent_initial_call=True,
    )
    def edit_styles(
        values: list[Any],
        idents: list[dict],
        styles: Any,
        selected: Any,
        origins: Any,
        extra: Any,
    ) -> Any:
        items = chosen(collection(origins, extra), selected)
        new = update_styles(items, styles, list(zip(idents, values)))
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
        Input("origins", "data"),
        Input("extra", "data"),
        Input("price-file", "data"),
        *control_inputs,
    )
    def show_prices(
        tab: str, selected: Any, origins: Any, extra: Any, rates: Any, *args: Any
    ) -> tuple[Any, Any]:
        if tab != "prices":
            return no_update, no_update  # a hidden graph would get a wrong width
        values = control_values(args)
        functions = [f for _, f in chosen(collection(origins, extra), selected)]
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
        State("origins", "data"),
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
        origins: Any,
        extra: Any,
        styles: Any,
        rates: Any,
        *args: Any,
    ) -> tuple[Any, str]:
        values = control_values(args)
        trigger = ctx.triggered_id
        if trigger == "export-session":
            stored = {name: layout.from_component(name, values[name]) for name in names}
            text = state.session_to_json(
                rows or [], stored, styles or {}, extra or [], origins or []
            )
            data = {
                "content": text,
                "filename": "explorer_session.json",
                "type": "application/json",
            }
            return data, "Session saved."
        coll = collection(origins, extra)
        result = render(coll, rows, values, styles, rates)
        functions = result["functions"]
        if not functions:
            return no_update, "Select functions first; there is nothing to export."
        labels = result["labels"]
        texts = [labels[ref.origin] for ref in result["refs"]]
        used = {ref.origin for ref in result["refs"]}
        if trigger == "export-csv":
            text = "﻿" + state.csv_download(result["curves"], labels)
            data = {"content": text, "filename": "cost_curves.csv", "type": "text/csv"}
            return data, f"CSV with {len(result['curves'])} curves."
        if trigger == "export-xlsx":
            attribution = {
                info.label: info.attribution
                for info in coll.origins()
                if info.name in used and info.attribution
            }
            content, message = state.excel_download(
                functions, result["curve_settings"], texts, attribution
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
            text = static_html(
                functions,
                result["curve_settings"],
                _one_attribution(state.attributions(coll, used)),
                texts,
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
        Output("origin-checklist", "value"),
        Output("probe-input", "value"),
        Output("session-note", "children"),
        *session_outputs,
        Input("session-upload", "contents"),
        prevent_initial_call=True,
    )
    def load_session(contents: Any) -> tuple[Any, ...]:
        unchanged = (no_update,) * (5 + n_controls)
        if not contents:
            return (*unchanged[:5], no_update, *unchanged[5:])
        try:
            text = base64.b64decode(str(contents).split(",", 1)[-1]).decode("utf-8-sig")
        except ValueError:
            return (*unchanged[:5], "The file could not be read.", *unchanged[5:])
        rows, controls, styles, extra, origins, message = state.session_from_json(text)
        defaults: tuple[Any, ...] = ([state.empty_row()], state.CONTROLS, {}, [], [])
        if message is not None and (rows, controls, styles, extra, origins) == defaults:
            # not a session file: keep the current session
            return (*unchanged[:5], message, *unchanged[5:])
        note = message or "Session loaded."
        probe = controls.get("probe_size")
        return (
            rows,
            styles,
            extra,
            origins,
            "" if probe is None else str(probe),
            note,
            *[layout.to_component(name, controls[name]) for name in names],
        )
