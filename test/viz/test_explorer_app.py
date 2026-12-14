"""Tests of the explorer app without a browser; all numbers are invented.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

import io
import json
from pathlib import Path

import numpy as np
import pytest
from openpyxl import load_workbook

from energy_technology_catalogs.costs import CostFunctionRegistry, FunctionRef
from energy_technology_catalogs.costs.viz.explorer import (
    callbacks,
    create_app,
    layout,
    state,
)
from energy_technology_catalogs.costs.viz.explorer.__main__ import build_parser

from .conftest import (
    INVENTED_ATTRIBUTION,
    OEP,
    SNAPSHOT,
    fake_load_origin,
    make_function,
    two_catalogs,
)


@pytest.fixture(autouse=True)
def fresh_cache():
    """Every test starts and ends with an empty catalog cache."""
    state.clear_catalog_cache()
    yield
    state.clear_catalog_cache()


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


def _row(function, origin=None) -> dict:
    return {
        **state.empty_row(),
        "technology": function.technology,
        "origin": origin,
        "source": function.source,
        "investment_year": function.investment_year,
    }


def _given(registry):
    return state.build_collection([], [], registry)


def _curve_names(figure) -> list[str]:
    return [t.name for t in figure.data if t.meta and t.meta["role"] == "curve"]


# ----------------------------------------------------------------------
# App and layout
# ----------------------------------------------------------------------


def test_create_app_builds_with_given_registry(registry):
    app = create_app(registry)
    # with a registry no catalog origin is ticked: nothing is loaded
    assert _by_id(app, "origin-checklist").value == []
    assert _by_id(app, "origins").data == []
    assert app.config.suppress_callback_exceptions is False


def test_create_app_rejects_unknown_source():
    with pytest.raises(ValueError, match="source must be one of"):
        create_app(source="somewhere")


def test_layout_has_origin_checklist_and_store(catalogs):
    app = create_app(source="snapshot")
    checklist = _by_id(app, "origin-checklist")
    assert [o["value"] for o in checklist.options] == list(state.CATALOG_ORIGINS)
    assert [o["label"] for o in checklist.options] == [
        state.catalog_label(name) for name in state.CATALOG_ORIGINS
    ]
    assert checklist.value == [SNAPSHOT]
    assert _by_id(app, "origins").data == [SNAPSHOT]
    ids = _ids(app)
    for name in ("origin-table", "comparison-note", "upload-functions", "footer"):
        assert name in ids
    # the single source dropdown and "Remove added" are gone
    assert "source" not in ids and "remove-added" not in ids
    assert _by_id(create_app(source="none"), "origins").data == []
    assert _by_id(create_app(source="auto"), "origins").data == [OEP]


def test_split_handles_are_labelled_separators(registry):
    app = create_app(registry)
    labels = {
        "split-controls": ("Resize the settings pane", "vertical"),
        "split-details": ("Resize the table pane", "horizontal"),
    }
    for name, (label, orientation) in labels.items():
        handle = _by_id(app, name).to_plotly_json()["props"]
        assert handle["role"] == "separator" and handle["tabIndex"] == 0
        assert handle["aria-label"] == label
        assert handle["aria-orientation"] == orientation
        assert "etc-split" in handle["className"].split()
    script = Path(app.config.assets_folder) / "resize.js"
    assert "SPDX-License-Identifier: MIT" in script.read_text(encoding="utf-8")[:400]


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
    assert len(stores) >= 10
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
        _, types = show_rows([state.empty_row()], [], [])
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
    result = callbacks.render(_given(registry), [_row(power_fn)], _defaults())
    assert [f.key for f in result["functions"]] == [power_fn.key]
    assert result["refs"] == [FunctionRef(state.GIVEN_ORIGIN, power_fn.key)]
    assert len(_curve_names(result["figure"])) == 1
    sizes = result["curves"][0].sizes
    np.testing.assert_allclose(
        result["curves"][0].specific,
        power_fn.calculate_cost(sizes, specific=True),
        rtol=1e-9,
    )
    assert result["messages"] == []
    assert result["plot_note"].startswith("1 function shown, net, with installation")


def test_render_draws_both_origins_of_one_key(catalogs):
    """Review Focus 1: the same key from two origins gives two curves."""
    collection = state.build_collection([OEP, SNAPSHOT], [])
    row = {**state.empty_row(), "technology": "test_store"}
    result = callbacks.render(collection, [row], _defaults())
    assert [ref.origin for ref in result["refs"]] == [OEP, SNAPSHOT]
    assert result["several_origins"] is True
    assert "origin" in result["plot_settings"].legend_fields
    names = _curve_names(result["figure"])
    assert len(names) == 2
    # long labels lose their middle, the origin at the end stays readable
    assert names[0].endswith("(OEP)") and names[1].endswith("(snapshot)")
    first, second = result["curves"]
    assert not np.allclose(first.specific, second.specific)
    # a style of one origin leaves the other alone
    styles = state.apply_style_edit(
        {}, state.ref_to_list(result["refs"][1]), "hidden", True
    )
    hidden = callbacks.render(collection, [row], _defaults(), styles)
    assert len(_curve_names(hidden["figure"])) == 1


def test_legend_has_no_origin_for_one_origin(catalogs):
    collection = state.build_collection([OEP, SNAPSHOT], [])
    row = {**state.empty_row(), "technology_type": "heat_pump", "origin": OEP}
    result = callbacks.render(collection, [row], _defaults())
    assert len(result["refs"]) == 3 and result["several_origins"] is False
    assert "origin" not in result["plot_settings"].legend_fields
    assert not any(
        state.catalog_label(OEP) in n for n in _curve_names(result["figure"])
    )


def test_status_and_footer_for_two_origins(catalogs, power_fn):
    extra = [
        {
            "origin": state.SESSION_ORIGIN,
            "label": state.SESSION_LABEL,
            "function": state.function_to_dict(power_fn),
        }
    ]
    view = callbacks.data_overview(state.build_collection([OEP, SNAPSHOT], extra))
    assert view["status"] == "6 cost functions from 3 origins"
    # the two readings share one attribution: it is shown once
    assert view["footer"][0] == "Data: Invented data "
    assert view["footer"].count("Data: Invented data ") == 1
    assert "CC0-1.0" in view["footer_title"]
    assert "https://example.org/table" in view["footer_title"]
    assert "1 equal, 1 different" in view["comparison"]
    cells = [c.children for c in _walk(view["table"]) if type(c).__name__ == "Td"]
    assert state.catalog_label(OEP) in cells and state.SESSION_LABEL in cells
    removes = [
        c.id
        for c in _walk(view["table"])
        if type(c).__name__ == "Button" and c.children == "Remove"
    ]
    assert removes == [{"type": "origin-remove", "origin": state.SESSION_ORIGIN}]
    one = callbacks.data_overview(state.build_collection([OEP], []))
    assert one["status"] == "3 cost functions from 1 origin"
    assert one["comparison"] == ""
    empty = callbacks.data_overview(state.build_collection([], []))
    assert empty["footer"] == ["No catalog data loaded."]


def test_failed_origin_is_reported_and_others_work(monkeypatch):
    """Review Focus 2: an origin that fails does not stop the others."""
    monkeypatch.setattr(
        state, "load_origin", fake_load_origin(two_catalogs(), failed=[OEP])
    )
    collection = state.build_collection([OEP, SNAPSHOT], [])
    view = callbacks.data_overview(collection)
    assert view["status"] == (
        f"2 cost functions from 1 origin; {state.catalog_label(OEP)}: not loaded"
    )
    texts = [c.children for c in _walk(view["table"]) if type(c).__name__ == "Td"]
    assert any(str(t).startswith("Not loaded:") and "offline" in t for t in texts)
    assert view["comparison"] == ""
    row = {**state.empty_row(), "technology": "test_store"}
    result = callbacks.render(collection, [row], _defaults())
    assert [ref.origin for ref in result["refs"]] == [SNAPSHOT]
    assert len(_curve_names(result["figure"])) == 1


def test_removed_origin_leaves_rows_styles_and_probe_consistent(power_fn):
    """Review Focus 3: entries of a removed origin are dropped without error."""
    origin, label = state.upload_origin([], "offer.csv")
    extra, _ = state.add_session_functions(
        state.build_collection([], []),
        [],
        [state.function_to_dict(power_fn)],
        origin,
        label,
    )
    before = state.build_collection([], extra)
    rows = [_row(power_fn, origin)]
    result = callbacks.render(before, rows, _defaults())
    ref = result["refs"][0]
    styles = state.apply_style_edit({}, state.ref_to_list(ref), "color", "#123456")
    selected = [state.ref_to_list(ref)]

    after = state.build_collection([], state.remove_origin_functions(extra, origin))
    fields = _fields(rows)
    cleaned = callbacks.update_rows(after, rows, fields)
    assert cleaned is not None and cleaned[0]["origin"] is None
    assert cleaned[0]["technology"] is None  # nothing of it is left
    result = callbacks.render(after, rows, _defaults(), styles)
    assert result["functions"] == [] and result["messages"] == []
    assert result["plot_settings"].styles is None
    assert state.chosen_functions(after, [state.ref_from_list(selected[0])]) == []
    items = state.chosen_functions(after, [ref])
    assert state.probe_table([f for _, f in items], 100, None).empty
    assert callbacks.update_styles(items, styles, []) is None


def test_render_keeps_net_and_tells_why_without_a_tax_rate(power_fn):
    no_rate = make_function(source="synthetic C", tax_rate=0.0)
    registry = CostFunctionRegistry()
    registry.add(power_fn)
    registry.add(no_rate)
    collection = _given(registry)
    values = {**_defaults(), "include_tax": layout.to_component("include_tax", True)}

    result = callbacks.render(collection, [_row(no_rate)], values)
    assert result["plot_note"].startswith("1 function shown, net, ")
    assert result["messages"] == [
        "No value-added tax rate is stored for the function shown; its cost stays net."
    ]
    net = callbacks.render(collection, [_row(no_rate)], _defaults())
    np.testing.assert_allclose(result["curves"][0].specific, net["curves"][0].specific)
    assert net["messages"] == []

    both = callbacks.render(collection, [_row(power_fn), _row(no_rate)], values)
    assert both["plot_note"].startswith("2 functions shown, gross where a rate is")
    assert both["messages"] == [
        "No value-added tax rate is stored for 1 of the 2 functions shown; "
        "their costs stay net."
    ]

    with_rate = callbacks.render(collection, [_row(power_fn)], values)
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
    result = callbacks.render(_given(registry), [state.empty_row()], _defaults())
    assert result["functions"] == [] and result["curves"] == []
    assert result["plot_note"] == "No function selected"
    assert not [t for t in result["figure"].data if t.meta]


def test_render_reports_other_units_and_bad_values(registry, power_fn, area_fn):
    values = {**_defaults(), "q_low": "2", "size_unit": "kW"}
    result = callbacks.render(_given(registry), [_row(power_fn), _row(area_fn)], values)
    assert len(result["curves"]) == 1
    assert len(result["notes"]) == 1 and "m2" in result["notes"][0]
    assert result["units"] == {"kW": 1, "m2": 1}
    assert len(result["messages"]) == 1 and "Lower quantile" in result["messages"][0]


def test_render_ignores_a_unit_that_is_not_selected(registry, power_fn):
    values = {**_defaults(), "size_unit": "m2"}
    result = callbacks.render(_given(registry), [_row(power_fn)], values)
    assert len(result["curves"]) == 1


def test_legend_fields_name_what_differs(power_fn, absolute_fn):
    assert callbacks.legend_fields([power_fn]) == ("technology", "investment_year")
    assert callbacks.legend_fields([power_fn, absolute_fn]) == ("source",)
    assert callbacks.legend_fields([power_fn, absolute_fn], ["A", "A"]) == ("source",)
    assert callbacks.legend_fields([power_fn, power_fn], ["A", "B"]) == (
        "technology",
        "origin",
    )
    assert callbacks.legend_fields([power_fn, absolute_fn], ["A", "B"]) == (
        "source",
        "origin",
    )


# ----------------------------------------------------------------------
# Selection rows and curve styles (idempotent callbacks)
# ----------------------------------------------------------------------


def _fields(rows) -> list:
    """Ids and values of the dropdowns as the rendered rows hold them."""
    return [
        ({"type": "row-field", "field": field, "index": index}, row.get(field))
        for index, row in enumerate(rows)
        for field in ("technology", "origin", "source", "investment_year")
    ]


def test_row_callback_is_idempotent(registry, power_fn):
    rows = [_row(power_fn), state.empty_row()]
    assert callbacks.update_rows(_given(registry), rows, _fields(rows)) is None


def test_row_edit_and_actions(registry, power_fn, area_fn):
    collection = _given(registry)
    rows = [state.empty_row()]
    fields = _fields(rows)
    fields[0] = (fields[0][0], power_fn.technology)
    edited = callbacks.update_rows(collection, rows, fields)
    assert edited is not None and edited[0]["technology"] == power_fn.technology

    added = callbacks.update_rows(collection, edited, _fields(edited), ["add-row"])
    assert added is not None and len(added) == 2
    removed = callbacks.update_rows(
        collection, added, _fields(added), [{"type": "row-remove", "index": 0}]
    )
    assert removed == [state.empty_row()]

    type_value = area_fn.technology_type.value
    typed = callbacks.update_rows(
        collection, rows, _fields(rows), ["add-type"], type_value
    )
    assert typed == [{**state.empty_row(), "technology_type": type_value}]
    assert (
        callbacks.update_rows(collection, rows, _fields(rows), ["add-type"], None)
        is None
    )


def test_added_function_is_selected_once(registry, power_fn):
    collection = _given(registry)
    ref = FunctionRef(state.GIVEN_ORIGIN, power_fn.key)
    mark = {"ref": state.ref_to_list(ref), "count": 1}
    rows = [state.empty_row()]
    new = callbacks.update_rows(collection, rows, _fields(rows), ["added"], None, mark)
    assert state.resolve_selection(collection, new) == [ref]
    assert new[0]["origin"] == state.GIVEN_ORIGIN
    assert (
        callbacks.update_rows(collection, new, _fields(new), ["added"], None, mark)
        is None
    )


def test_selection_rows_render_cleaned_values(registry, power_fn):
    rows = [{**_row(power_fn), "source": "no such source"}]
    drawn = callbacks.selection_rows(_given(registry), rows)
    dropdowns = [c for c in _walk(drawn[0]) if type(c).__name__ == "Dropdown"]
    assert [d.id["field"] for d in dropdowns] == [
        "technology",
        "origin",
        "source",
        "investment_year",
    ]
    assert [d.value for d in dropdowns] == [power_fn.technology, None, None, 2025]
    assert dropdowns[1].placeholder == "All origins"
    spans = [
        c.className
        for c in drawn[0].children
        if type(c).__name__ == "Div" and "etc-field" in c.className
    ]
    assert [s.split("--")[1].split()[0] for s in spans] == ["8", "4", "4", "4", "4"]
    origin_options = dropdowns[1].options
    assert origin_options == [
        {"label": f"{state.GIVEN_LABEL} (2)", "value": state.GIVEN_ORIGIN}
    ]


def _style_fields(items, overrides) -> list:
    rows = state.style_table(items, overrides)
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
    items = [(FunctionRef(OEP, f.key), f) for f in (power_fn, absolute_fn)]
    fields = _style_fields(items, {})
    assert callbacks.update_styles(items, {}, fields) is None

    edited = [
        (
            ident,
            "#112233" if ident == {"type": "style", "field": "color", "row": 1} else v,
        )
        for ident, v in fields
    ]
    styles = callbacks.update_styles(items, {}, edited)
    assert styles == {
        json.dumps(state.ref_to_list(items[1][0])): {"color": "#112233"},
    }
    assert callbacks.update_styles(items, styles, _style_fields(items, styles)) is None

    hidden = [
        (ident, [] if ident == {"type": "style", "field": "shown", "row": 0} else v)
        for ident, v in fields
    ]
    assert list(callbacks.update_styles(items, {}, hidden).values()) == [
        {"hidden": True}
    ]
    invalid = [
        (ident, "wide" if ident["field"] == "width" else v) for ident, v in fields
    ]
    assert callbacks.update_styles(items, {}, invalid) is None


def test_style_rows_name_the_origin_for_several_origins(power_fn):
    labels = {OEP: "Reading 1", SNAPSHOT: "Reading 2"}
    both = [(FunctionRef(OEP, power_fn.key), power_fn)]
    both.append((FunctionRef(SNAPSHOT, power_fn.key), power_fn))
    table = callbacks.style_rows(both, {}, labels)
    heads = [c.children for c in _walk(table) if type(c).__name__ == "Th"]
    assert heads[0] == "Origin"
    cells = [c.children for c in _walk(table) if type(c).__name__ == "Td"]
    assert "Reading 1" in cells and "Reading 2" in cells
    one = callbacks.style_rows(both[:1], {}, labels)
    assert "Origin" not in [c.children for c in _walk(one) if type(c).__name__ == "Th"]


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
    result = callbacks.render(_given(registry), [_row(power_fn)], _defaults())
    content, message = state.excel_download(
        result["functions"], result["curve_settings"]
    )
    workbook = load_workbook(io.BytesIO(content))
    assert "Evaluation" in workbook.sheetnames
    assert message == "Workbook with 1 cost functions."


def test_static_download_payload_is_html(registry, power_fn):
    result = callbacks.render(_given(registry), [_row(power_fn)], _defaults())
    text = callbacks.static_html(
        result["functions"],
        result["curve_settings"],
        {"attribution": "Invented data", "license": "CC0-1.0"},
        [state.GIVEN_LABEL],
    )
    assert text.lstrip().lower().startswith("<!doctype html")
    assert power_fn.technology in text and "Invented data" in text
    assert state.GIVEN_LABEL in text


def test_footer_names_the_attribution():
    assert callbacks.footer_children([]) == ["No catalog data loaded."]
    assert callbacks.footer_title([]) == "No catalog data loaded."
    attribution = {
        "attribution": "Invented data",
        "license": "CC0-1.0",
        "url": "https://example.org",
    }
    parts = callbacks.footer_children([attribution])
    assert parts[0] == "Data: Invented data " and parts[1] == "License: CC0-1.0. "
    assert parts[2].href == "https://example.org"
    other = {**INVENTED_ATTRIBUTION, "attribution": "Other invented data"}
    title = callbacks.footer_title([attribution, other])
    assert "Invented data License: CC0-1.0." in title
    assert "Other invented data" in title


def test_component_values_round_trip():
    for name, value in state.CONTROLS.items():
        held = layout.to_component(name, value)
        stored = layout.from_component(name, held)
        assert layout.to_component(name, stored) == held
    assert layout.to_component("include_tax", True) == ["on"]
    assert layout.to_component("size_min", None) == ""
