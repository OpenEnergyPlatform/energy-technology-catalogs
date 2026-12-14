"""Tests of the explorer state functions; all numbers are invented.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

import ast
import base64
import io
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import energy_technology_catalogs.sources as sources
from energy_technology_catalogs.costs import (
    CostFunctionCollection,
    CostFunctionKey,
    CostFunctionRegistry,
    FunctionRef,
    PowerLaw,
    PriceIndex,
    write_cost_functions,
)
from energy_technology_catalogs.costs.viz import CurveSettings, PlotSettings
from energy_technology_catalogs.costs.viz.explorer import state

from .conftest import (
    INVENTED_ATTRIBUTION,
    OEP,
    SNAPSHOT,
    fake_load_origin,
    make_function,
    two_catalogs,
)


EXPLORER_DIR = Path(state.__file__).parent
ALLOWED_MODULES = {
    "energy_technology_catalogs.costs",
    "energy_technology_catalogs.costs.viz",
    "energy_technology_catalogs.costs.export",
    "energy_technology_catalogs.sources",
}
EXPLORER_PACKAGE = "energy_technology_catalogs.costs.viz.explorer"


@pytest.fixture(autouse=True)
def fresh_cache():
    """Every test starts and ends with an empty catalog cache."""
    state.clear_catalog_cache()
    yield
    state.clear_catalog_cache()


@pytest.fixture
def session_dicts(power_fn, absolute_fn):
    """Two entries of the store ``extra``: one fitted, one from a file."""
    return [
        {
            "origin": state.SESSION_ORIGIN,
            "label": state.SESSION_LABEL,
            "function": state.function_to_dict(power_fn),
        },
        {
            "origin": "file:offer.csv",
            "label": "offer.csv",
            "function": state.function_to_dict(absolute_fn),
        },
    ]


def _b64(data: bytes) -> str:
    return "data:application/octet-stream;base64," + base64.b64encode(data).decode()


# ----------------------------------------------------------------------
# Import rule
# ----------------------------------------------------------------------


def test_explorer_imports_public_api_only():
    files = sorted(EXPLORER_DIR.glob("*.py"))
    assert any(path.name == "state.py" for path in files)
    violations = []
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:  # relative import of the explorer's own modules
                    continue
                names = [node.module or ""]
            else:
                continue
            for name in names:
                if path.name == "state.py" and name.split(".")[0] == "dash":
                    violations.append(f"{path.name}: {name}")
                public = name in ALLOWED_MODULES or name.startswith(EXPLORER_PACKAGE)
                if name.startswith("energy_technology_catalogs") and not public:
                    violations.append(f"{path.name}: {name}")
    assert violations == []


# ----------------------------------------------------------------------
# Catalog origins, uploads and the collection
# ----------------------------------------------------------------------


def _given(registry) -> CostFunctionCollection:
    """Collection with ``registry`` as the origin "given" only."""
    return state.build_collection([], [], registry)


def _entry(function, origin=state.SESSION_ORIGIN, label=state.SESSION_LABEL) -> dict:
    return {
        "origin": origin,
        "label": label,
        "function": state.function_to_dict(function),
    }


def test_load_origin_is_cached_and_retried_after_failure(monkeypatch):
    calls = []

    def fail(catalog, source, issues=None, **kwargs):
        calls.append(source)
        raise OSError("no network")

    monkeypatch.setattr(sources, "load_cost_functions", fail)
    info, registry = state.load_origin(OEP)
    assert info.failed is True and info.name == OEP and info.kind == "catalog"
    assert len(registry) == 0 and "no network" in info.message
    assert calls == ["oep"]

    def succeed(catalog, source, issues=None, **kwargs):
        calls.append(source)
        result = CostFunctionRegistry()
        result.add(make_function())
        return result

    monkeypatch.setattr(sources, "load_cost_functions", succeed)
    # the failure is kept for a while: every callback asks for the origins
    # and must not wait for the network each time
    again, registry = state.load_origin(OEP)
    assert calls == ["oep"] and again.failed and len(registry) == 0
    # after the waiting time (or clear_catalog_cache) the origin is tried again
    monkeypatch.setattr(state, "FAILURE_RETRY_S", 0.0)
    info, registry = state.load_origin(OEP)
    assert calls == ["oep", "oep"]
    assert info.failed is False and len(registry) == 1
    # a loaded origin is cached: the same registry object, no new load
    _, cached = state.load_origin(OEP)
    assert cached is registry and calls == ["oep", "oep"]


def test_load_snapshot_origin_reports_count_and_attribution():
    info, registry = state.load_origin(SNAPSHOT)
    assert len(registry) > 0 and info.failed is False
    assert info.label == state.catalog_label(SNAPSHOT)
    assert info.n_issues >= 0
    assert info.attribution["license"] == "CC-BY-4.0"


def test_load_unknown_origin_raises():
    with pytest.raises(ValueError, match="origin"):
        state.load_origin("elsewhere")


def test_default_origins(monkeypatch):
    registries = two_catalogs()
    monkeypatch.setattr(state, "load_origin", fake_load_origin(registries))
    assert state.default_origins("auto") == [OEP]
    assert state.default_origins("oep") == [OEP]
    assert state.default_origins("snapshot") == [SNAPSHOT]
    assert state.default_origins("none") == []
    monkeypatch.setattr(state, "load_origin", fake_load_origin(registries, [OEP]))
    assert state.default_origins("auto") == [SNAPSHOT]
    with pytest.raises(ValueError, match="source"):
        state.default_origins("elsewhere")


def test_upload_csv_roundtrip(tmp_path, registry):
    path = tmp_path / "functions.csv"
    write_cost_functions(registry, path)
    functions, message = state.read_upload("functions.csv", _b64(path.read_bytes()))
    assert len(functions) == len(registry)
    assert "functions.csv" in message
    json.dumps(functions)
    keys = {state.function_from_dict(d).key for d in functions}
    assert keys == {f.key for f in registry}


def test_upload_json_without_prefix(tmp_path, power_fn):
    path = tmp_path / "one.json"
    write_cost_functions([power_fn], path)
    content = base64.b64encode(path.read_bytes()).decode()
    functions, _ = state.read_upload("one.json", content)
    assert state.function_from_dict(functions[0]) == power_fn


@pytest.mark.parametrize(
    "filename, content",
    [
        ("broken.csv", _b64(b"technology;source\nonly;two columns\n")),
        ("broken.csv", "not base64 at all !!!"),
        ("table.txt", _b64(b"1;2")),
        ("broken.xlsx", _b64(b"not a workbook")),
        ("", None),
    ],
)
def test_upload_rejected_gives_message(filename, content):
    functions, message = state.read_upload(filename, content)
    assert functions == []
    assert message


def test_upload_capped_at_500(tmp_path):
    many = [make_function(source=f"synthetic {i}") for i in range(503)]
    path = tmp_path / "many.json"
    write_cost_functions(many, path)
    functions, message = state.read_upload("many.json", _b64(path.read_bytes()))
    assert len(functions) == state.MAX_SESSION_FUNCTIONS == 500
    assert "500" in message


def test_build_collection_keeps_origins_apart(monkeypatch, power_fn):
    snapshot = CostFunctionRegistry()
    snapshot.add(power_fn)
    monkeypatch.setattr(state, "load_origin", fake_load_origin({SNAPSHOT: snapshot}))
    extra = [_entry(power_fn, "file:offer.csv", "offer.csv")]  # same key
    collection = state.build_collection([SNAPSHOT], extra)
    assert collection.find(power_fn.key) == [
        FunctionRef(SNAPSHOT, power_fn.key),
        FunctionRef("file:offer.csv", power_fn.key),
    ]
    assert collection.info("file:offer.csv").kind == "file"
    assert collection.info("file:offer.csv").label == "offer.csv"
    assert len(snapshot) == 1  # the cached registry is not changed
    # unknown origin names in the store are ignored
    assert len(state.build_collection([SNAPSHOT, "elsewhere"], [])) == 1


def test_build_collection_keeps_all_kinds_and_the_given_registry(all_kinds, power_fn):
    given = CostFunctionRegistry()
    given.add(power_fn)
    extra = [_entry(f) for f in all_kinds] + [{"origin": "session", "function": 1}]
    collection = state.build_collection([], extra, given)
    assert [info.name for info in collection.origins()] == [
        state.GIVEN_ORIGIN,
        state.SESSION_ORIGIN,
    ]
    assert collection.info(state.GIVEN_ORIGIN).label == state.GIVEN_LABEL
    assert collection.info(state.SESSION_ORIGIN).label == "Fitted and calibrated"
    assert len(collection) == len(all_kinds) + 1  # the unreadable entry is skipped
    assert {f.form.kind for f in all_kinds} == {
        f.form.kind for f in collection.registry(state.SESSION_ORIGIN)
    }
    assert len(given) == 1


def test_upload_becomes_its_own_origin(power_fn, absolute_fn):
    collection = state.build_collection([], [])
    origin, label = state.upload_origin([], "offer.csv")
    assert (origin, label) == ("file:offer.csv", "offer.csv")
    new = [state.function_to_dict(power_fn), state.function_to_dict(absolute_fn)]
    extra, message = state.add_session_functions(collection, [], new, origin, label)
    assert [entry["origin"] for entry in extra] == ["file:offer.csv"] * 2
    assert [entry["label"] for entry in extra] == ["offer.csv"] * 2
    assert "Added 2 cost functions" in message
    json.dumps(extra)
    collection = state.build_collection([], extra)
    assert collection.refs() == [
        FunctionRef("file:offer.csv", power_fn.key),
        FunctionRef("file:offer.csv", absolute_fn.key),
    ]


def test_second_upload_of_a_name_is_numbered(power_fn):
    extra = [_entry(power_fn, "file:offer.csv", "offer.csv")]
    assert state.upload_origin(extra, "offer.csv") == (
        "file:offer.csv (2)",
        "offer.csv (2)",
    )
    extra.append(_entry(power_fn, "file:offer.csv (2)", "offer.csv (2)"))
    assert state.upload_origin(extra, "offer.csv")[0] == "file:offer.csv (3)"
    assert state.upload_origin(extra, "other.csv")[0] == "file:other.csv"
    # the same key in two uploads: two origins, no renaming
    collection = state.build_collection([], extra)
    assert len(collection.find(power_fn.key)) == 2


def test_add_session_functions_numbers_duplicate_sources(power_fn):
    new = [state.function_to_dict(power_fn)] * 3
    collection = state.build_collection([], [])
    extra, message = state.add_session_functions(
        collection, [], new, state.SESSION_ORIGIN, state.SESSION_LABEL
    )
    sources_ = [entry["function"]["source"] for entry in extra]
    assert sources_ == ["synthetic A", "synthetic A (2)", "synthetic A (3)"]
    assert "numbered source" in message
    again, _ = state.add_session_functions(
        state.build_collection([], extra),
        extra,
        [state.function_to_dict(power_fn)],
        state.SESSION_ORIGIN,
        state.SESSION_LABEL,
    )
    assert again[-1]["function"]["source"] == "synthetic A (4)"
    # a key of another origin is no clash
    other, message = state.add_session_functions(
        state.build_collection([], extra),
        extra,
        [state.function_to_dict(power_fn)],
        "file:x.csv",
        "x.csv",
    )
    assert other[-1]["function"]["source"] == "synthetic A"
    assert "numbered" not in message


def test_add_session_functions_capped():
    store = [_entry(make_function(source=f"s {i}")) for i in range(499)]
    new = [state.function_to_dict(make_function(source=f"t {i}")) for i in range(3)]
    collection = state.build_collection([], store)
    functions, message = state.add_session_functions(
        collection, store, new, state.SESSION_ORIGIN, state.SESSION_LABEL
    )
    assert len(functions) == 500
    assert "500" in message


def test_remove_origin_cleans_rows_and_styles(power_fn, absolute_fn):
    """Review Focus 3: stale rows, styles and refs are dropped without error."""
    extra = [
        _entry(power_fn, "file:offer.csv", "offer.csv"),
        _entry(absolute_fn),
    ]
    collection = state.build_collection([], extra)
    gone = FunctionRef("file:offer.csv", power_fn.key)
    kept = FunctionRef(state.SESSION_ORIGIN, absolute_fn.key)
    row = {**state.empty_row(), "technology": "test_heat_pump"}
    row["origin"] = "file:offer.csv"
    assert state.resolve_selection(collection, [row]) == [gone]
    styles = state.apply_style_edit({}, state.ref_to_list(gone), "color", "#123456")
    styles = state.apply_style_edit(styles, state.ref_to_list(kept), "dash", "dot")
    assert set(state.styles_for_plot(styles, collection.refs())) == {gone, kept}

    extra = state.remove_origin_functions(extra, "file:offer.csv")
    assert [entry["origin"] for entry in extra] == [state.SESSION_ORIGIN]
    collection = state.build_collection([], extra)
    cleaned = state.clean_row(collection, row)
    assert cleaned["origin"] is None and cleaned["technology"] == "test_heat_pump"
    assert gone not in state.resolve_selection(collection, [cleaned])
    assert state.resolve_selection(collection, [cleaned]) == [kept]
    assert state.resolve_selection(collection, [row]) == []
    assert state.styles_for_plot(styles, collection.refs()) == {kept: {"dash": "dot"}}
    # removing an origin that is not in the store changes nothing
    assert state.remove_origin_functions(extra, "file:none.csv") == extra


def test_comparison_note_for_two_catalog_origins(catalogs):
    one = state.build_collection([OEP], [])
    assert state.comparison_note(one) == ""
    both = state.build_collection([OEP, SNAPSHOT], [])
    expected = both.compare(OEP, SNAPSHOT).summary()
    assert state.comparison_note(both) == expected
    assert "1 equal, 1 different, 1 only in" in expected
    # file and session origins are not compared
    with_file = state.build_collection(
        [OEP], [_entry(make_function(), "file:a.csv", "a.csv")]
    )
    assert state.comparison_note(with_file) == ""


def test_origin_status_reports_failed_origin(monkeypatch, power_fn):
    registries = two_catalogs()
    monkeypatch.setattr(state, "load_origin", fake_load_origin(registries, [OEP]))
    collection = state.build_collection([OEP, SNAPSHOT], [_entry(power_fn)])
    status = state.origin_status(collection)
    json.dumps(status)
    assert [row["name"] for row in status] == [OEP, SNAPSHOT, state.SESSION_ORIGIN]
    failed = status[0]
    assert failed["failed"] is True and failed["n_functions"] == 0
    assert "offline" in failed["message"]
    assert status[1]["failed"] is False and status[1]["n_functions"] == 2
    assert status[1]["n_issues"] == 1 and status[1]["kind"] == "catalog"
    assert status[2]["kind"] == "session" and status[2]["n_functions"] == 1
    text = state.status_text(collection)
    assert text.startswith("3 cost functions from 2 origins")
    assert text.endswith(f"; {state.catalog_label(OEP)}: not loaded")


def test_status_text_uses_singular_forms(power_fn):
    collection = state.build_collection([], [_entry(power_fn)])
    assert state.status_text(collection) == "1 cost function from 1 origin"


def test_attributions_are_distinct(catalogs, power_fn):
    collection = state.build_collection([OEP, SNAPSHOT], [_entry(power_fn)])
    assert state.attributions(collection) == [INVENTED_ATTRIBUTION]
    assert state.attributions(state.build_collection([], [_entry(power_fn)])) == []


# ----------------------------------------------------------------------
# Selection
# ----------------------------------------------------------------------


def test_empty_row_selects_nothing(registry):
    assert state.resolve_selection(_given(registry), [state.empty_row()]) == []
    assert state.resolve_selection(_given(registry), []) == []


def test_union_without_duplicates(registry, power_fn, area_fn):
    rows = [
        {**state.empty_row(), "technology": "test_heat_pump"},
        {**state.empty_row(), "source": "synthetic A"},
        {**state.empty_row(), "technology_type": "solar_thermal"},
    ]
    refs = state.resolve_selection(_given(registry), rows)
    keys = [ref.key for ref in refs]
    assert len(refs) == len(set(refs))
    assert keys[0] == power_fn.key  # sorted within the first row
    assert set(keys) == {
        power_fn.key,
        area_fn.key,
        registry.filter(technology="test_heat_pump", source="synthetic B")[0].key,
    }
    assert all(isinstance(ref, FunctionRef) for ref in refs)
    assert all(isinstance(key, CostFunctionKey) for key in keys)
    assert {ref.origin for ref in refs} == {state.GIVEN_ORIGIN}


def test_selection_accepts_lists_and_string_years(registry):
    rows = [
        {
            **state.empty_row(),
            "technology": ["test_linear", "test_constant"],
            "investment_year": "2025",
        }
    ]
    refs = state.resolve_selection(_given(registry), rows)
    assert [ref.key.technology for ref in refs] == ["test_constant", "test_linear"]


def test_row_without_origin_selects_every_origin(catalogs):
    collection = state.build_collection([OEP, SNAPSHOT], [])
    row = {**state.empty_row(), "technology": "test_store"}
    refs = state.resolve_selection(collection, [row])
    assert [ref.origin for ref in refs] == [OEP, SNAPSHOT]
    assert refs[0].key == refs[1].key
    items = state.selected_functions(collection, [row])
    assert [ref for ref, _ in items] == refs
    assert items[0][1] != items[1][1]  # each origin's own function


def test_row_with_origin_selects_one(catalogs):
    collection = state.build_collection([OEP, SNAPSHOT], [])
    row = {**state.empty_row(), "technology": "test_store", "origin": SNAPSHOT}
    refs = state.resolve_selection(collection, [row])
    assert [ref.origin for ref in refs] == [SNAPSHOT]


def test_cascade_counts(registry):
    collection = _given(registry)
    options = state.row_options(collection, state.empty_row())
    types = {o["value"]: o for o in options["technology_type"]}
    assert set(types) == {"heat_pump", "solar_thermal"}
    assert types["heat_pump"]["label"].endswith("(9)")
    assert types["solar_thermal"]["label"].endswith("(1)")
    row = {
        **state.empty_row(),
        "technology_type": "heat_pump",
        "technology": "test_heat_pump",
    }
    options = state.row_options(collection, row)
    assert [o["value"] for o in options["source"]] == ["synthetic A", "synthetic B"]
    assert [o["value"] for o in options["investment_year"]] == [2025]
    # technologies stay restricted by the type only
    assert len(options["technology"]) == 8
    json.dumps(options)


def test_cascade_counts_include_origin(catalogs, power_fn):
    collection = state.build_collection([OEP, SNAPSHOT], [_entry(power_fn)])
    options = state.row_options(collection, state.empty_row())
    assert options["origin"] == [
        {"label": f"{state.catalog_label(OEP)} (3)", "value": OEP},
        {"label": f"{state.catalog_label(SNAPSHOT)} (2)", "value": SNAPSHOT},
        {"label": "Fitted and calibrated (1)", "value": state.SESSION_ORIGIN},
    ]
    techs = {o["value"]: o["label"] for o in options["technology"]}
    assert techs["test_store"] == "test_store (2)"  # one per origin
    row = {**state.empty_row(), "technology": "test_grid"}
    options = state.row_options(collection, row)
    assert [o["value"] for o in options["origin"]] == [OEP]
    row = {**state.empty_row(), "origin": SNAPSHOT}
    options = state.row_options(collection, row)
    assert [o["value"] for o in options["source"]] == ["catalog X"]
    assert options["source"][0]["label"] == "catalog X (2)"


def test_clean_row_drops_values_not_in_options(registry):
    row = {
        **state.empty_row(),
        "technology_type": "solar_thermal",
        "technology": "test_heat_pump",
    }
    cleaned = state.clean_row(_given(registry), row)
    assert cleaned["technology"] is None
    assert cleaned["technology_type"] == "solar_thermal"


def test_add_and_remove_row():
    rows = [state.empty_row()]
    rows2 = state.add_row(rows)
    assert len(rows2) == 2 and len(rows) == 1
    template = {**state.empty_row(), "technology": "x"}
    rows3 = state.add_row(rows2, template)
    assert rows3[-1] == template and rows3[-1] is not template
    assert state.remove_row(rows3, 2) == rows2
    assert state.remove_row(rows3, 7) == rows3
    assert state.remove_row([template], 0) == [state.empty_row()]


def test_refs_travel_as_lists(power_fn):
    ref = FunctionRef(OEP, power_fn.key)
    value = state.ref_to_list(ref)
    assert value == [OEP, "test_heat_pump", "synthetic A", 2025]
    assert state.ref_from_list(json.loads(json.dumps(value))) == ref
    for bad in (["a", "b", 2025], "text", [OEP, "a", "b", "soon"]):
        with pytest.raises(ValueError):
            state.ref_from_list(bad)


# ----------------------------------------------------------------------
# Controls and price indices
# ----------------------------------------------------------------------


def test_settings_from_controls_defaults():
    curve, plot, messages = state.settings_from_controls({})
    assert isinstance(curve, CurveSettings) and isinstance(plot, PlotSettings)
    assert messages == []
    assert curve.include_installation is True
    assert curve.target_year is None
    assert plot.quantity == "specific"
    assert plot.log_x is True
    assert curve.quantiles == (0.05, 0.95)
    json.dumps(state.CONTROLS)


def test_settings_from_controls_reads_browser_values():
    values = {
        "quantity": "absolute",
        "include_tax": ["on"],
        "include_installation": [],
        "size_min": "10",
        "size_max": "1000,5",
        "q_low": "0,1",
        "adjust_prices": True,
        "target_year": "2024",
        "title": "  My plot ",
        "font_size": 16,
    }
    curve, plot, messages = state.settings_from_controls(values)
    assert messages == []
    assert curve.include_tax is True and curve.include_installation is False
    assert (curve.size_min, curve.size_max) == (10.0, 1000.5)
    assert curve.quantiles == (0.1, 0.95)
    assert curve.target_year == 2024
    assert isinstance(curve.price_index, PriceIndex)
    assert plot.quantity == "absolute" and plot.title == "My plot"
    assert plot.font_size == 16


@pytest.mark.parametrize(
    "values, name",
    [
        ({"size_min": "abc"}, "size_min"),
        ({"size_min": "100", "size_max": "10"}, "size_max"),
        ({"q_low": "0.99", "q_high": "0.5"}, "q_high"),
        ({"q_low": 0}, "q_low"),
        ({"coverage": "1.5"}, "coverage"),
        ({"band_opacity": -1}, "band_opacity"),
        ({"quantity": "volume"}, "quantity"),
        ({"adjust_prices": True, "target_year": "1066"}, "target_year"),
        ({"probe_size": "-5"}, "probe_size"),
        ({"font_size": "huge"}, "font_size"),
    ],
)
def test_settings_from_controls_reports_invalid_input(values, name):
    curve, plot, messages = state.settings_from_controls(values)
    assert len(messages) == 1
    assert state.CONTROL_LABELS[name] in messages[0]
    assert curve.quantiles[0] < curve.quantiles[1]


def test_settings_from_controls_applies_style_overrides(power_fn):
    ref = FunctionRef(OEP, power_fn.key)
    overrides = state.apply_style_edit({}, state.ref_to_list(ref), "color", "#123456")
    _, plot, _ = state.settings_from_controls({}, style_overrides=overrides)
    assert plot.styles == {ref: {"color": "#123456"}}
    # only the styles of the given refs are passed on
    _, plot, _ = state.settings_from_controls(
        {}, style_overrides=overrides, refs=[FunctionRef(SNAPSHOT, power_fn.key)]
    )
    assert plot.styles is None


def test_build_price_indices():
    values = {
        "price_index": "constant",
        "constant_rate_percent": "2,5",
        "compare_index": "default",
    }
    used, named = state.build_price_indices(values, None)
    assert used.rates[1950] == pytest.approx(0.025)
    assert used.rates[2060] == pytest.approx(0.025)
    assert list(named) == ["Constant rate", "Destatis producer prices"]
    used, named = state.build_price_indices(
        {"price_index": "file"}, {"2020": 0.1, "2021": 0.2}
    )
    assert used.rates == {2020: 0.1, 2021: 0.2}
    assert list(named) == ["From a file"]
    # a file index without a file falls back to the default
    used, named = state.build_price_indices({"price_index": "file"}, None)
    assert list(named) == ["Destatis producer prices"]


def test_read_price_index_upload():
    csv = b"year;rate\n2020;0,02\n2021;0,03\n"
    rates, message = state.read_price_index_upload("index.csv", _b64(csv))
    assert rates == {"2020": 0.02, "2021": 0.03}
    assert "2020" in message
    json.dumps(rates)
    buffer = io.BytesIO()
    pd.DataFrame({"year": [2019, 2020], "rate": [0.01, 0.05]}).to_excel(
        buffer, index=False
    )
    rates, _ = state.read_price_index_upload("index.xlsx", _b64(buffer.getvalue()))
    assert rates == {"2019": 0.01, "2020": 0.05}
    for name, content in [
        ("index.csv", _b64(b"nothing here")),
        ("index.pdf", _b64(b"x")),
        ("index.csv", None),
    ]:
        rates, message = state.read_price_index_upload(name, content)
        assert rates is None and message


def test_price_factor_summary(index):
    functions = [
        make_function(price_year=2020),
        make_function(source="synthetic C", price_year=2022),
        make_function(source="synthetic D", price_year=2022),
    ]
    text = state.price_factor_summary(functions, CurveSettings(), None)
    assert "not adjusted" in text
    assert "2020, 2022." in text
    settings = CurveSettings(target_year=2025, price_index=index)
    compare = PriceIndex({year: 0.0 for year in range(2020, 2026)})
    text = state.price_factor_summary(functions, settings, compare)
    low = index.factor(2022, 2025)
    high = index.factor(2020, 2025)
    assert f"{low:.4g} to {high:.4g}" in text
    assert "comparison index: 1 to 1." in text
    assert state.price_factor_summary([], settings, None)


# ----------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------


def test_details_table_columns(power_fn, absolute_fn, all_kinds):
    table = state.details_table([power_fn, absolute_fn, *all_kinds])
    assert list(table.columns) == state.DETAILS_COLUMNS
    assert len(table) == 2 + len(all_kinds)
    assert table["Function"][0] == "test_heat_pump | synthetic A | 2025"
    assert table["Fixed O&M"][1] is None
    assert table["Lifetime in a"][0] is None
    assert table["Size max"][0] == 1000.0
    assert "€" in " ".join(table.columns) or "Currency" in table.columns
    assert "exponent = -0.25" in table["Parameters"][0]
    json.dumps(table.to_dict("records"))


def test_probe_table(power_fn, absolute_fn):
    table = state.probe_table([power_fn, absolute_fn], 5.0, CurveSettings())
    assert table["Function"].tolist() == [power_fn.name, absolute_fn.name]
    assert table["Size range"].tolist() == ["outside, limit value used"] * 2
    assert any("€/kW" in column for column in table.columns)
    assert table.iloc[1][[c for c in table.columns if "Lower" in c][0]] is None
    json.dumps(table.to_dict("records"))
    inside = state.probe_table([power_fn], 100.0, CurveSettings(extrapolate=True))
    assert inside["Size range"][0] == "inside"
    outside = state.probe_table([power_fn], 5000.0, CurveSettings(extrapolate=True))
    assert outside["Size range"][0] == "outside, extrapolated"
    specific = [c for c in table.columns if c.startswith("Specific")][0]
    assert isinstance(inside[specific][0], float)
    assert state.probe_table([power_fn], None, CurveSettings()).empty
    assert state.probe_table([power_fn], -1, CurveSettings()).empty


def test_tables_name_the_origin(power_fn):
    labels = ["Origin one", "Origin two"]
    details = state.details_table([power_fn, power_fn], labels)
    assert list(details.columns) == ["Origin", *state.DETAILS_COLUMNS]
    assert details["Origin"].tolist() == labels
    probe = state.probe_table([power_fn, power_fn], 100.0, CurveSettings(), labels)
    assert probe.columns[0] == "Origin" and probe["Origin"].tolist() == labels
    assert "Origin" not in state.probe_table([power_fn], 100.0, CurveSettings())


# ----------------------------------------------------------------------
# Curve styles
# ----------------------------------------------------------------------


def _items(*functions, origin=OEP):
    return [(FunctionRef(origin, f.key), f) for f in functions]


def test_style_table_and_edits(power_fn, absolute_fn):
    items = _items(power_fn, absolute_fn)
    ref = items[0][0]
    value = state.ref_to_list(ref)
    rows = state.style_table(items, {})
    assert [row["ref"] for row in rows] == [
        value,
        state.ref_to_list(items[1][0]),
    ]
    assert rows[0]["color"].startswith("#") and rows[0]["hidden"] is False
    json.dumps(rows)
    overrides = state.apply_style_edit({}, value, "color", "#AbCdEf")
    overrides = state.apply_style_edit(overrides, value, "width", "3,5")
    overrides = state.apply_style_edit(overrides, value, "dash", "dot")
    overrides = state.apply_style_edit(overrides, value, "label", "My curve")
    overrides = state.apply_style_edit(overrides, value, "hidden", True)
    json.dumps(overrides)
    rows = state.style_table(items[:1], overrides)
    assert rows[0]["color"] == "#AbCdEf" and rows[0]["width"] == 3.5
    assert rows[0]["label"] == "My curve" and rows[0]["hidden"] is True
    styles = state.styles_for_plot(overrides)
    assert styles[ref] == {
        "color": "#AbCdEf",
        "width": 3.5,
        "dash": "dot",
        "label": "My curve",
        "hidden": True,
    }
    cleared = state.apply_style_edit(overrides, value, "label", "")
    assert "label" not in state.styles_for_plot(cleared)[ref]


def test_style_table_separates_origins_of_one_key(power_fn):
    """Review Focus 1: the same key in two origins is styled on its own."""
    items = _items(power_fn) + _items(power_fn, origin=SNAPSHOT)
    rows = state.style_table(items, {}, {OEP: "Reading 1", SNAPSHOT: "Reading 2"})
    assert [row["origin"] for row in rows] == ["Reading 1", "Reading 2"]
    assert rows[0]["color"] == rows[1]["color"] and rows[0]["dash"] != rows[1]["dash"]
    overrides = state.apply_style_edit({}, rows[1]["ref"], "hidden", True)
    rows = state.style_table(items, overrides)
    assert [row["hidden"] for row in rows] == [False, True]
    # a style of a version 1 session (by key) applies to every origin
    old = {json.dumps(["test_heat_pump", "synthetic A", 2025]): {"width": 4.0}}
    rows = state.style_table(items, old)
    assert [row["width"] for row in rows] == [4.0, 4.0]
    assert state.styles_for_plot(old, [items[0][0]]) == {power_fn.key: {"width": 4.0}}


@pytest.mark.parametrize(
    "field, value",
    [
        ("color", "red"),
        ("color", "#12345"),
        ("dash", "wavy"),
        ("width", 0.1),
        ("width", "9"),
        ("width", "x"),
        ("unknown", 1),
        ("hidden", "maybe"),
    ],
)
def test_invalid_style_edit_leaves_overrides(power_fn, field, value):
    value_ref = state.ref_to_list(FunctionRef(OEP, power_fn.key))
    before = state.apply_style_edit({}, value_ref, "color", "#123456")
    assert state.apply_style_edit(before, value_ref, field, value) == before
    assert state.apply_style_edit(before, ["no", "ref"], "color", "#000000") == before


# ----------------------------------------------------------------------
# Fit and calibration (Review Focus 4)
# ----------------------------------------------------------------------


META = {
    "technology": "fitted pump",
    "technology_type": "heat_pump",
    "size_unit": "kW",
    "investment_year": 2024,
    "currency": "EUR",
}


def test_parse_points_accepts_separators_and_decimal_comma():
    sizes, costs, message = state.parse_points("10;3,5\n100\t2,1\n1000 1,2")
    assert message is None
    assert sizes.tolist() == [10.0, 100.0, 1000.0]
    assert costs.tolist() == [3.5, 2.1, 1.2]
    sizes, costs, _ = state.parse_points("10,3.5\n100, 2.1\n 1000 ; 1.2 ")
    assert costs.tolist() == [3.5, 2.1, 1.2]


def test_parse_points_skips_header_and_blank_lines():
    sizes, costs, message = state.parse_points("size;cost\n\n10;5\n   \n20;4\n\n")
    assert message is None
    assert sizes.tolist() == [10.0, 20.0] and costs.tolist() == [5.0, 4.0]


@pytest.mark.parametrize(
    "text",
    ["", "size;cost", "10;5\nabc;4", "10;5;7", "10", "10;nan", "inf;3"],
)
def test_parse_points_bad_text_gives_message(text):
    sizes, costs, message = state.parse_points(text)
    assert message and sizes.size == 0 and costs.size == 0


def test_parse_points_rejects_non_positive_size():
    _, _, message = state.parse_points("10;5\n0;4\n-3;2")
    assert message and "positive" in message


def test_fit_too_few_points_gives_message():
    result, report = state.run_fit("10;5", "power_law", "specific", META)
    assert result is None and report["message"]
    result, report = state.run_fit("10;5\n20;4", "polynomial", "specific", META)
    assert result is None and report["message"]
    result, report = state.run_fit("garbage", "power_law", "specific", META)
    assert result is None and report["message"]


def test_fit_bad_meta_or_kind_gives_message():
    text = "10;5\n20;4\n40;3"
    result, report = state.run_fit(text, "spline", "specific", META)
    assert result is None and report["message"]
    result, report = state.run_fit(
        text, "linear", "specific", {**META, "technology_type": "rocket"}
    )
    assert result is None and report["message"]
    result, report = state.run_fit(
        text, "linear", "specific", {**META, "investment_year": "soon"}
    )
    assert result is None and report["message"]


def test_fit_recovers_power_law():
    form = PowerLaw(0.0, 3000.0, -0.25)
    sizes = [10.0, 30.0, 100.0, 300.0, 1000.0]
    text = "\n".join(f"{s};{float(form.evaluate(s))}" for s in sizes)
    result, report = state.run_fit(text, "power_law", "specific", META)
    assert result is not None
    json.dumps(result)
    json.dumps(report)
    function = state.function_from_dict(result)
    assert function.source == "fitted (session)"
    assert function.technology == "fitted pump"
    assert (function.size_min, function.size_max) == (10.0, 1000.0)
    np.testing.assert_allclose(
        function.form.evaluate(np.array(sizes)),
        form.evaluate(np.array(sizes)),
        rtol=1e-5,
    )
    assert report["r_squared"] > 0.999
    assert report["n_points"] == 5
    assert "€/kW" in report["message"] and "R²" in report["message"]
    assert report["form"]["kind"] == "power_law"
    figure = state.fit_figure(report)
    assert len(figure.data) == 2


def test_fit_absolute_basis_uses_currency_unit():
    result, report = state.run_fit("10;100\n20;180\n40;300", "linear", "absolute", META)
    assert result is not None and result["cost_basis"] == "absolute"
    assert "RMSE" in report["message"] and "€/kW" not in report["message"]


def test_fit_piecewise_keeps_points():
    text = "100;800\n10;1200\n1000;500"
    result, report = state.run_fit(text, "piecewise_linear", "specific", META)
    assert result is not None
    form = state.function_from_dict(result).form
    assert form.sizes == (10.0, 100.0, 1000.0)
    np.testing.assert_allclose(form.values, (1200.0, 800.0, 500.0))
    assert report["rmse"] == pytest.approx(0.0, abs=1e-9)


def test_fit_polynomial_uses_degree_two():
    text = "\n".join(
        f"{s};{900 - 0.8 * s + 0.0004 * s * s}" for s in (10, 50, 200, 800)
    )
    result, _ = state.run_fit(text, "polynomial", "specific", META)
    assert len(state.function_from_dict(result).form.parameters()) == 3


@pytest.mark.parametrize("method", ["proportional", "vertical_shift", "coefficient"])
def test_calibrated_function_hits_point(method):
    original = make_function()
    result, message = state.run_calibration(
        state.function_to_dict(original), "100", 900.0, method
    )
    assert result is not None, message
    function = state.function_from_dict(result)
    assert function.source == "calibrated (session)"
    assert float(function.calculate_cost(100.0)) == pytest.approx(900.0, rel=1e-9)
    assert message


def test_calibration_problems_give_message():
    data = state.function_to_dict(make_function())
    for size, cost, method in [
        (0, 10, "proportional"),
        ("x", 10, "proportional"),
        (100, 10, "magic"),
        (100, "nan", "vertical_shift"),
    ]:
        result, message = state.run_calibration(data, size, cost, method)
        assert result is None and message
    result, message = state.run_calibration({"broken": True}, 100, 10, "proportional")
    assert result is None and message
    result, message = state.run_calibration(data, 5000, 900, "proportional")
    assert result is not None and "outside" in message


# ----------------------------------------------------------------------
# Session
# ----------------------------------------------------------------------


def test_session_roundtrip_v2(session_dicts, power_fn):
    rows = [{**state.empty_row(), "technology": "test_heat_pump", "origin": OEP}]
    controls = {**state.CONTROLS, "quantity": "absolute"}
    ref = state.ref_to_list(FunctionRef(OEP, power_fn.key))
    styles = state.apply_style_edit({}, ref, "width", 4)
    text = state.session_to_json(rows, controls, styles, session_dicts, [SNAPSHOT])
    assert json.loads(text)["version"] == 2
    rows2, controls2, styles2, extra2, origins2, message = state.session_from_json(text)
    assert message is None
    assert rows2 == rows and controls2 == controls and styles2 == styles
    assert extra2 == session_dicts
    assert origins2 == [SNAPSHOT]


def test_session_v1_still_loads(catalogs, power_fn, absolute_fn):
    key = json.dumps(["test_heat_pump", "synthetic A", 2025])
    text = json.dumps(
        {
            "format": "etc-explorer-session",
            "version": 1,
            "rows": [{"technology": "test_heat_pump", "source": "synthetic A"}],
            "controls": {"quantity": "absolute"},
            "styles": {key: {"width": 4}},
            "functions": [
                state.function_to_dict(power_fn),
                state.function_to_dict(absolute_fn),
            ],
        }
    )
    rows, controls, styles, extra, origins, message = state.session_from_json(text)
    assert message is None
    assert rows == [
        {**state.empty_row(), "technology": "test_heat_pump", "source": "synthetic A"}
    ]
    assert rows[0]["origin"] is None  # applies to every origin
    assert controls["quantity"] == "absolute"
    assert styles == {key: {"width": 4.0}}
    assert [entry["origin"] for entry in extra] == [state.SESSION_ORIGIN] * 2
    assert [entry["label"] for entry in extra] == [state.SESSION_LABEL] * 2
    assert extra[0]["function"] == state.function_to_dict(power_fn)
    assert origins == state.default_origins("auto") == [OEP]
    # the style by key applies to the function of every origin
    collection = state.build_collection(origins, extra)
    refs = state.resolve_selection(collection, rows)
    assert refs == [FunctionRef(state.SESSION_ORIGIN, power_fn.key)]
    plot_styles = state.styles_for_plot(styles, refs)
    assert plot_styles == {power_fn.key: {"width": 4.0}}


@pytest.mark.parametrize(
    "text",
    [
        "",
        "not json",
        "[1, 2]",
        json.dumps({"format": "other"}),
        json.dumps({"format": "etc-explorer-session", "version": 1, "rows": "x"}),
        json.dumps({"format": "etc-explorer-session", "version": 2, "origins": "x"}),
        json.dumps({"format": "etc-explorer-session", "version": 9}),
    ],
)
def test_session_from_garbage_gives_message(text):
    rows, controls, styles, extra, origins, message = state.session_from_json(text)
    assert message
    assert rows == [state.empty_row()]
    assert controls == state.CONTROLS and styles == {} and extra == []
    assert origins == []


def test_session_drops_unreadable_functions(session_dicts):
    broken = [
        {"origin": "session", "label": "x", "function": {"x": 1}},
        {"origin": OEP, "label": "x", "function": session_dicts[0]["function"]},
        "text",
    ]
    text = state.session_to_json(
        [], {"unknown": 1}, {}, [*session_dicts, *broken], [OEP, "elsewhere"]
    )
    rows, controls, _, extra, origins, message = state.session_from_json(text)
    assert extra == session_dicts
    assert message == "Functions that could not be read and were left out: 3."
    assert "unknown" not in controls
    assert rows == [state.empty_row()]
    assert origins == [OEP]


# ----------------------------------------------------------------------
# Exports
# ----------------------------------------------------------------------


def test_csv_has_header_and_rows(power_fn, absolute_fn):
    from energy_technology_catalogs.costs.viz import compute_curves

    curves, _ = compute_curves(
        [power_fn, absolute_fn], CurveSettings(n_points=5), origins=[OEP, SNAPSHOT]
    )
    text = state.csv_download(curves, {OEP: "Reading 1", SNAPSHOT: "Reading 2"})
    lines = text.strip().splitlines()
    assert lines[0].split(";")[:4] == [
        "origin",
        "technology",
        "source",
        "investment_year",
    ]
    assert len(lines) == 1 + sum(curve.sizes.size for curve in curves)
    frame = pd.read_csv(io.StringIO(text), sep=";")
    assert frame["specific"].dtype == float
    assert set(frame["origin"]) == {"Reading 1", "Reading 2"}
    assert "," not in lines[1].replace(";", "")
    empty = state.csv_download([])
    assert empty.strip().split(";")[:2] == ["origin", "technology"]


def test_excel_download_is_workbook(power_fn, absolute_fn):
    from openpyxl import load_workbook

    settings = CurveSettings(target_year=2024, quantiles=(0.1, 0.9))
    data, message = state.excel_download([power_fn, absolute_fn], settings)
    assert data is not None and message
    book = load_workbook(io.BytesIO(data))
    assert "README" in book.sheetnames
    data, _ = state.excel_download(
        [power_fn, power_fn],
        settings,
        ["Reading 1", "Reading 2"],
        {"Reading 1": INVENTED_ATTRIBUTION},
    )
    book = load_workbook(io.BytesIO(data))
    readme = " ".join(
        str(cell.value)
        for row in book["README"].iter_rows()
        for cell in row
        if cell.value is not None
    )
    assert "Invented data" in readme and "CC0-1.0" in readme
    names = [row[1].value for row in book["Parameters"].iter_rows(min_row=2)]
    assert names == [f"{power_fn.name} [Reading 1]", f"{power_fn.name} [Reading 2]"]


def test_excel_download_problems_give_message(power_fn):
    data, message = state.excel_download([], CurveSettings())
    assert data is None and message
    data, message = state.excel_download([power_fn], CurveSettings(target_year=2190))
    assert data is None and message
    # the same key without origins cannot be told apart
    data, message = state.excel_download([power_fn, power_fn], CurveSettings())
    assert data is None and message


def test_function_dicts_are_json(power_fn):
    data = state.function_to_dict(power_fn)
    assert json.loads(json.dumps(data)) == data
    assert state.function_from_dict(data) == power_fn
    assert not math.isnan(data["size_min"])


# ----------------------------------------------------------------------
# Inputs a user can reach (review of the explorer)
# ----------------------------------------------------------------------


def test_file_index_without_rates_gives_message():
    values = {"adjust_prices": True, "price_index": "file"}
    curve, _, messages = state.settings_from_controls(values, None)
    assert len(messages) == 1 and "no index file is loaded" in messages[0]
    assert curve.price_index is not None
    _, _, messages = state.settings_from_controls(values, {"2020": 0.02, "2021": 0.03})
    assert messages == []


@pytest.mark.parametrize("year", ["", None, "2025.5", "soon"])
def test_fit_year_must_be_a_whole_number(year):
    text = "10;5\n20;4\n40;3"
    result, report = state.run_fit(
        text, "linear", "specific", {**META, "investment_year": year}
    )
    assert result is None
    assert report["message"] == "Enter the year as a whole number, e.g. 2025."


def test_fit_accepts_a_year_typed_as_decimal():
    text = "10;5\n20;4\n40;3"
    result, _ = state.run_fit(
        text, "linear", "specific", {**META, "investment_year": "2025.0"}
    )
    assert result is not None and result["investment_year"] == 2025


def test_session_drops_invalid_style_values(session_dicts):
    key = json.dumps([OEP, "a", "s", 2020])
    styles = {key: {"width": "x", "color": "#112233"}, "other": {"dash": "zigzag"}}
    text = state.session_to_json([state.empty_row()], {}, styles, [], [])
    _, _, loaded, _, _, message = state.session_from_json(text)
    assert loaded == {key: {"color": "#112233"}}
    assert "Curve style values that were invalid and left out: 2." in message


def test_session_names_the_limit_for_surplus_functions(session_dicts, monkeypatch):
    monkeypatch.setattr(state, "MAX_SESSION_FUNCTIONS", 1)
    assert len(session_dicts) >= 2
    text = state.session_to_json([state.empty_row()], {}, {}, session_dicts[:2], [])
    _, _, _, functions, _, message = state.session_from_json(text)
    assert len(functions) == 1
    assert "could not be read" not in message
    assert "beyond the limit of 1 per session that were left out: 1." in message


def test_minor_grid_control():
    assert state.CONTROLS["minor_grid"] is False
    _, plot, messages = state.settings_from_controls(dict(state.CONTROLS))
    assert plot.minor_grid is False and messages == []
    _, plot, _ = state.settings_from_controls({**state.CONTROLS, "minor_grid": True})
    assert plot.minor_grid is True


def test_clearing_a_label_also_clears_a_label_stored_by_key(power_fn):
    """A version 1 session stores styles by key; they apply to every origin."""
    ref = FunctionRef("A", power_fn.key)
    by_key = json.dumps(
        [power_fn.technology, power_fn.source, power_fn.investment_year]
    )
    overrides = {by_key: {"label": "My label", "width": 4}}
    cleared = state.apply_style_edit(overrides, state.ref_to_list(ref), "label", "")
    assert cleared == {by_key: {"width": 4}}
    only_label = state.apply_style_edit(
        {by_key: {"label": "My label"}}, state.ref_to_list(ref), "label", ""
    )
    assert only_label == {}
