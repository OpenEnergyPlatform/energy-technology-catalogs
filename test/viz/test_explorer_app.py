"""Tests of the explorer app without a browser; all numbers are invented.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

import io

import numpy as np
import pytest
from openpyxl import load_workbook

from energy_technology_catalogs.costs import CostFunctionRegistry
from energy_technology_catalogs.costs.viz.explorer import (
    callbacks,
    create_app,
    layout,
    state,
)
from energy_technology_catalogs.costs.viz.explorer.__main__ import build_parser

from .conftest import make_function


def _walk(component):
    """Every component of a layout tree."""
    yield component
    children = getattr(component, "children", None)
    if children is None:
        return
    for child in children if isinstance(children, list | tuple) else [children]:
        if hasattr(child, "to_plotly_json"):
            yield from _walk(child)


def _ids(app) -> list:
    return [c.id for c in _walk(app.layout) if getattr(c, "id", None) is not None]


def _by_id(app, name):
    return next(c for c in _walk(app.layout) if getattr(c, "id", None) == name)


def _defaults() -> dict:
    """Control values as the components hold them at the start."""
    return {
        name: layout.to_component(name, value) for name, value in state.CONTROLS.items()
    }


def _row(function) -> dict:
    return {
        **state.empty_row(),
        "technology": function.technology,
        "source": function.source,
        "investment_year": function.investment_year,
    }


# ----------------------------------------------------------------------
# App and layout
# ----------------------------------------------------------------------


def test_create_app_builds_with_given_registry(registry):
    app = create_app(registry)
    source = _by_id(app, "source")
    assert source.value == layout.GIVEN
    assert [option["value"] for option in source.options][0] == layout.GIVEN
    assert app.config.suppress_callback_exceptions is False


def test_create_app_rejects_unknown_source():
    with pytest.raises(ValueError, match="source must be one of"):
        create_app(source="somewhere")


def test_layout_contains_all_setting_ids(registry):
    ids = _ids(create_app(registry))
    assert set(layout.SETTINGS) == set(state.CONTROLS)
    for name, (ident, prop) in layout.SETTINGS.items():
        assert ident in ids, name
        assert prop == ("data" if name in layout.STORED else "value")


def test_no_duplicate_ids(registry):
    ids = [str(ident) for ident in _ids(create_app(registry))]
    assert len(ids) == len(set(ids))


def test_stores_are_memory_and_no_interval(registry):
    components = list(_walk(create_app(registry).layout))
    stores = [c for c in components if type(c).__name__ == "Store"]
    assert len(stores) >= 9
    assert all(getattr(c, "storage_type", "memory") == "memory" for c in stores)
    assert not [c for c in components if type(c).__name__ == "Interval"]
    assert not [c for c in components if getattr(c, "persistence", None)]


def test_every_button_has_a_text_label(registry):
    buttons = [
        c for c in _walk(create_app(registry).layout) if type(c).__name__ == "Button"
    ]
    assert len(buttons) > 15
    assert all(isinstance(b.children, str) and b.children.strip() for b in buttons)


def test_default_tabs_are_rendered_explicitly(registry):
    app = create_app(registry)
    for group, active in layout.DEFAULT_TABS.items():
        for key in layout.TAB_GROUPS[group]:
            assert _by_id(app, f"{group}-panel-{key}").hidden is (key != active)


def test_two_apps_in_one_process_keep_their_registries(power_fn, area_fn):
    apps = []
    for function in (power_fn, area_fn):
        own = CostFunctionRegistry()
        own.add(function)
        apps.append(create_app(own))
    first, second = apps
    outputs = "..selection-rows.children...type-choice.options.."
    shown = []
    for app in (first, second):
        show_rows = app.callback_map[outputs]["callback"].__wrapped__
        _, types = show_rows([state.empty_row()], layout.GIVEN, [])
        shown.append([option["value"] for option in types])
    assert shown[0] == [power_fn.technology_type.value]
    assert shown[1] == [area_fn.technology_type.value]
    assert shown[0] != shown[1]


def test_cli_parses_arguments():
    options = build_parser().parse_args(["--source", "snapshot", "--port", "8123"])
    assert (options.source, options.port, options.host, options.debug) == (
        "snapshot",
        8123,
        "127.0.0.1",
        False,
    )
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--source", "elsewhere"])


# ----------------------------------------------------------------------
# Render
# ----------------------------------------------------------------------


def test_render_returns_figure_for_selection(registry, power_fn):
    result = callbacks.render(registry, [_row(power_fn)], _defaults())
    assert [f.key for f in result["functions"]] == [power_fn.key]
    curves = [t for t in result["figure"].data if t.meta["role"] == "curve"]
    assert len(curves) == 1
    sizes = result["curves"][0].sizes
    np.testing.assert_allclose(
        result["curves"][0].specific,
        power_fn.calculate_cost(sizes, specific=True),
        rtol=1e-9,
    )
    assert result["messages"] == []
    assert result["plot_note"].startswith("1 function shown, net, with installation")


def test_render_keeps_net_and_tells_why_without_a_tax_rate(power_fn):
    no_rate = make_function(source="synthetic C", tax_rate=0.0)
    registry = CostFunctionRegistry()
    registry.add(power_fn)
    registry.add(no_rate)
    values = {**_defaults(), "include_tax": layout.to_component("include_tax", True)}

    result = callbacks.render(registry, [_row(no_rate)], values)
    assert result["plot_note"].startswith("1 function shown, net, ")
    assert result["messages"] == [
        "No value-added tax rate is stored for the function shown; its cost stays net."
    ]
    net = callbacks.render(registry, [_row(no_rate)], _defaults())
    np.testing.assert_allclose(result["curves"][0].specific, net["curves"][0].specific)
    assert net["messages"] == []

    both = callbacks.render(registry, [_row(power_fn), _row(no_rate)], values)
    assert both["plot_note"].startswith("2 functions shown, gross where a rate is")
    assert both["messages"] == [
        "No value-added tax rate is stored for 1 of the 2 functions shown; "
        "their costs stay net."
    ]

    with_rate = callbacks.render(registry, [_row(power_fn)], values)
    assert with_rate["plot_note"].startswith("1 function shown, gross, ")
    assert with_rate["messages"] == []


def test_cost_panel_says_when_the_range_settings_apply(registry):
    texts = [
        c.children
        for c in _walk(create_app(registry).layout)
        if type(c).__name__ == "P" and isinstance(c.children, str)
    ]
    assert any("only when" in text and "Size from" in text for text in texts)


def test_render_empty_selection(registry):
    result = callbacks.render(registry, [state.empty_row()], _defaults())
    assert result["functions"] == [] and result["curves"] == []
    assert result["plot_note"] == "No function selected"
    assert not [t for t in result["figure"].data if t.meta]


def test_render_reports_other_units_and_bad_values(registry, power_fn, area_fn):
    values = {**_defaults(), "q_low": "2", "size_unit": "kW"}
    result = callbacks.render(registry, [_row(power_fn), _row(area_fn)], values)
    assert len(result["curves"]) == 1
    assert len(result["notes"]) == 1 and "m2" in result["notes"][0]
    assert result["units"] == {"kW": 1, "m2": 1}
    assert len(result["messages"]) == 1 and "Lower quantile" in result["messages"][0]


def test_render_ignores_a_unit_that_is_not_selected(registry, power_fn):
    values = {**_defaults(), "size_unit": "m2"}
    result = callbacks.render(registry, [_row(power_fn)], values)
    assert len(result["curves"]) == 1


def test_legend_fields_name_what_differs(power_fn, absolute_fn):
    assert callbacks.legend_fields([power_fn]) == ("technology", "investment_year")
    assert callbacks.legend_fields([power_fn, absolute_fn]) == ("source",)


# ----------------------------------------------------------------------
# Selection rows and curve styles (idempotent callbacks)
# ----------------------------------------------------------------------


def _fields(rows) -> list:
    """Ids and values of the dropdowns as the rendered rows hold them."""
    return [
        ({"type": "row-field", "field": field, "index": index}, row.get(field))
        for index, row in enumerate(rows)
        for field in ("technology", "source", "investment_year")
    ]


def test_row_callback_is_idempotent(registry, power_fn):
    rows = [_row(power_fn), state.empty_row()]
    assert callbacks.update_rows(registry, rows, _fields(rows)) is None


def test_row_edit_and_actions(registry, power_fn, area_fn):
    rows = [state.empty_row()]
    fields = _fields(rows)
    fields[0] = (fields[0][0], power_fn.technology)
    edited = callbacks.update_rows(registry, rows, fields)
    assert edited is not None and edited[0]["technology"] == power_fn.technology

    added = callbacks.update_rows(registry, edited, _fields(edited), ["add-row"])
    assert added is not None and len(added) == 2
    removed = callbacks.update_rows(
        registry, added, _fields(added), [{"type": "row-remove", "index": 0}]
    )
    assert removed == [state.empty_row()]

    type_value = area_fn.technology_type.value
    typed = callbacks.update_rows(
        registry, rows, _fields(rows), ["add-type"], type_value
    )
    assert typed == [{**state.empty_row(), "technology_type": type_value}]
    assert (
        callbacks.update_rows(registry, rows, _fields(rows), ["add-type"], None) is None
    )


def test_added_function_is_selected_once(registry, power_fn):
    mark = {"key": state.key_to_list(power_fn.key), "count": 1}
    rows = [state.empty_row()]
    new = callbacks.update_rows(registry, rows, _fields(rows), ["added"], None, mark)
    assert state.resolve_selection(registry, new) == [power_fn.key]
    assert (
        callbacks.update_rows(registry, new, _fields(new), ["added"], None, mark)
        is None
    )


def test_selection_rows_render_cleaned_values(registry, power_fn):
    rows = [{**_row(power_fn), "source": "no such source"}]
    drawn = callbacks.selection_rows(registry, rows)
    dropdowns = [c for c in _walk(drawn[0]) if type(c).__name__ == "Dropdown"]
    assert [d.value for d in dropdowns] == [power_fn.technology, None, 2025]


def _style_fields(functions, overrides) -> list:
    rows = state.style_table(functions, overrides)
    fields = []
    for index, row in enumerate(rows):
        values = {
            "label": row["label"],
            "color": row["color"],
            "dash": row["dash"],
            "width": f"{row['width']:g}",
            "shown": [] if row["hidden"] else ["on"],
        }
        fields += [
            ({"type": "style", "field": field, "row": index}, value)
            for field, value in values.items()
        ]
    return fields


def test_style_callback_is_idempotent_and_applies_edits(power_fn, absolute_fn):
    functions = [power_fn, absolute_fn]
    fields = _style_fields(functions, {})
    assert callbacks.update_styles(functions, {}, fields) is None

    edited = [
        (
            ident,
            "#112233" if ident == {"type": "style", "field": "color", "row": 1} else v,
        )
        for ident, v in fields
    ]
    styles = callbacks.update_styles(functions, {}, edited)
    assert list(styles.values()) == [{"color": "#112233"}]
    assert (
        callbacks.update_styles(functions, styles, _style_fields(functions, styles))
        is None
    )

    hidden = [
        (ident, [] if ident == {"type": "style", "field": "shown", "row": 0} else v)
        for ident, v in fields
    ]
    assert list(callbacks.update_styles(functions, {}, hidden).values()) == [
        {"hidden": True}
    ]
    invalid = [
        (ident, "wide" if ident["field"] == "width" else v) for ident, v in fields
    ]
    assert callbacks.update_styles(functions, {}, invalid) is None


# ----------------------------------------------------------------------
# Tables and downloads
# ----------------------------------------------------------------------


def test_cell_text_rounds_for_reading():
    assert callbacks.cell_text(None) == callbacks.MISSING
    assert callbacks.cell_text(float("nan")) == callbacks.MISSING
    assert callbacks.cell_text(True) == "yes"
    assert callbacks.cell_text(2025) == "2025"
    assert callbacks.cell_text(188650.4) == "188,650"
    assert callbacks.cell_text(754.63) == "754.6"
    assert callbacks.cell_text(0.30001) == "0.3"


def test_frame_table_marks_number_columns(power_fn, absolute_fn):
    table = callbacks.frame_table(state.details_table([power_fn, absolute_fn]), "none")
    head = table.children[0].children.children
    classes = {th.children: th.className for th in head}
    assert classes["Size min"] == "etc-number"
    assert classes["Function"] is None
    assert len(table.children[1].children) == 2
    empty = callbacks.frame_table(state.details_table([]), "Nothing selected.")
    assert empty.children == "Nothing selected."


def test_excel_download_payload_is_workbook(registry, power_fn):
    result = callbacks.render(registry, [_row(power_fn)], _defaults())
    content, message = state.excel_download(
        result["functions"], result["curve_settings"]
    )
    workbook = load_workbook(io.BytesIO(content))
    assert "Evaluation" in workbook.sheetnames
    assert message == "Workbook with 1 cost functions."


def test_static_download_payload_is_html(registry, power_fn):
    result = callbacks.render(registry, [_row(power_fn)], _defaults())
    text = callbacks.static_html(
        result["functions"],
        result["curve_settings"],
        {"attribution": "Invented data", "license": "CC0-1.0"},
    )
    assert text.lstrip().lower().startswith("<!doctype html")
    assert power_fn.technology in text and "Invented data" in text


def test_footer_names_the_attribution():
    assert callbacks.footer_children({"attribution": None}) == [
        "No catalog data loaded."
    ]
    parts = callbacks.footer_children(
        {
            "attribution": {
                "attribution": "Invented data",
                "license": "CC0-1.0",
                "url": "https://example.org",
            }
        }
    )
    assert parts[0] == "Data: Invented data " and parts[1] == "License: CC0-1.0. "
    assert parts[2].href == "https://example.org"


def test_component_values_round_trip():
    for name, value in state.CONTROLS.items():
        held = layout.to_component(name, value)
        stored = layout.from_component(name, held)
        assert layout.to_component(name, stored) == held
    assert layout.to_component("include_tax", True) == ["on"]
    assert layout.to_component("size_min", None) == ""
