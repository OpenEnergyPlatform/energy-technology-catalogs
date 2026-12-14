"""Tests of the cost function loader.

Adapters are replaced by stubs with synthetic results, except in the
fallback test, which runs the real adapter on synthetic rows.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

import logging
import os
from pathlib import Path
from unittest.mock import Mock

import pytest

import energy_technology_catalogs.sources as sources
from energy_technology_catalogs.costs import (
    CostBasis,
    CostFunction,
    CostFunctionCollection,
    CostFunctionRegistry,
    PowerLaw,
    TechnologyType,
)
from energy_technology_catalogs.sources import (
    ADAPTERS,
    CatalogSpec,
    ConversionError,
    ConversionIssue,
    ConversionResult,
    KWWTechnikkatalogAdapter,
    OEPUnavailable,
    catalog_attribution,
    load_collection,
    load_cost_functions,
)


def _function(technology="T", year=2026):
    return CostFunction(
        technology=technology,
        source="Synthetic source",
        technology_type=TechnologyType.GAS_BOILER,
        size_unit="kW",
        investment_year=year,
        size_min=1.0,
        size_max=10.0,
        form=PowerLaw(0.0, 100.0, 0.9),
        cost_basis=CostBasis.ABSOLUTE,
    )


class StubAdapter:
    name = "stub"
    table = "stub_table"
    snapshot_path = Path("stub.csv")
    attribution = {
        "title": "Stub catalog",
        "license": "CC0-1.0",
        "attribution": "Stub attribution",
        "url": "https://example.org/stub",
    }

    def __init__(self, functions=(), issues=()):
        self.result = ConversionResult(list(functions), list(issues))
        self.sources = []

    def fetch(self, source="auto"):
        self.sources.append(source)
        return Mock()

    def to_cost_functions(self, raw):
        return self.result


@pytest.fixture
def stub(monkeypatch):
    def install(functions=(), issues=()):
        adapter = StubAdapter(functions, issues)
        monkeypatch.setitem(ADAPTERS, "kww_technikkatalog", lambda: adapter)
        return adapter

    return install


def test_returns_registry_with_functions(stub):
    adapter = stub([_function(year=2026), _function(year=2030)])
    registry = load_cost_functions()
    assert isinstance(registry, CostFunctionRegistry)
    assert registry.investment_years() == [2026, 2030]
    assert adapter.sources == ["auto"]


@pytest.mark.parametrize("source", ["oep", "snapshot", "auto"])
def test_source_is_passed_to_fetch(stub, source):
    adapter = stub([_function()])
    load_cost_functions(source=source)
    assert adapter.sources == [source]


def test_extends_given_registry(stub):
    stub([_function("T")])
    registry = CostFunctionRegistry()
    registry.add(_function("Earlier"))
    assert load_cost_functions(registry=registry) is registry
    assert registry.technologies() == ["Earlier", "T"]


def test_unknown_catalog_raises():
    with pytest.raises(ValueError, match="kww_technikkatalog"):
        load_cost_functions("no_such_catalog")


def test_invalid_source_raises(stub):
    adapter = stub()
    with pytest.raises(ValueError, match="web"):
        load_cost_functions(source="web")
    assert adapter.sources == []


def test_strict_raises_on_error_issue(stub):
    issues = [
        ConversionIssue("T", "parameter_a", "u1", "broken", "error"),
        ConversionIssue("U", "", "", "fine", "warning"),
    ]
    stub([_function("U")], issues)
    registry = CostFunctionRegistry()
    with pytest.raises(ConversionError, match="T") as error:
        load_cost_functions(strict=True, registry=registry)
    assert "broken" in str(error.value)
    assert "fine" not in str(error.value)
    assert len(registry) == 0


def test_strict_passes_without_errors(stub):
    stub([_function()], [ConversionIssue("T", "", "", "note", "warning")])
    assert len(load_cost_functions(strict=True)) == 1


def test_non_strict_logs_issues(stub, caplog):
    issues = [
        ConversionIssue("T", "parameter_a", "u1", "broken", "error"),
        ConversionIssue("U", "fixed_om", "", "look at this", "warning"),
        ConversionIssue("U", "size", "", "label used", "info"),
    ]
    stub([_function("U")], issues)
    with caplog.at_level(logging.DEBUG, logger="energy_technology_catalogs.sources"):
        registry = load_cost_functions()
    assert len(registry) == 1
    records = [
        r for r in caplog.records if r.name.startswith("energy_technology_catalogs")
    ]
    levels = {record.levelno for record in records}
    messages = {record.levelno: record.getMessage() for record in records}
    assert levels == {logging.ERROR, logging.WARNING, logging.DEBUG}
    assert "broken" in messages[logging.ERROR] and "T" in messages[logging.ERROR]
    assert "look at this" in messages[logging.WARNING]
    assert "label used" in messages[logging.DEBUG]


def test_auto_falls_back_once(
    monkeypatch, caplog, raw_rows, mapping_file, snapshot_file
):
    client = Mock()
    client.rows.side_effect = OEPUnavailable("down")
    adapter = KWWTechnikkatalogAdapter(
        client=client,
        snapshot_path=snapshot_file(raw_rows()),
        mapping_path=mapping_file(),
    )
    monkeypatch.setitem(ADAPTERS, "kww_technikkatalog", lambda: adapter)
    with caplog.at_level(logging.WARNING):
        registry = load_cost_functions(source="auto")
    assert len(registry) == 2
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1
    assert "snapshot" in warnings[0].getMessage()


def test_issues_list_receives_the_conversion_issues(stub):
    issue = ConversionIssue("T", "Parameter", "7", "synthetic warning", "warning")
    stub([_function()], [issue])
    collected: list[ConversionIssue] = []
    registry = load_cost_functions(issues=collected)
    assert collected == [issue]
    assert len(registry) == 1


def test_default_call_leaves_no_issues_argument_needed(stub):
    stub([_function()], [])
    assert len(load_cost_functions()) == 1


def test_catalog_attribution_of_stub_is_a_copy(stub):
    adapter = stub()
    result = catalog_attribution()
    assert result == adapter.attribution
    result["title"] = "changed"
    assert adapter.attribution["title"] == "Stub catalog"


def test_catalog_attribution_keys_and_license():
    result = catalog_attribution("kww_technikkatalog")
    assert set(result) == {"title", "license", "attribution", "url"}
    assert result["license"] == "CC-BY-4.0"
    assert "CC BY 4.0" in result["attribution"]
    assert result["url"].startswith("https://openenergyplatform.org/")


def test_catalog_attribution_unknown_catalog_raises():
    with pytest.raises(ValueError, match="unknown catalog"):
        catalog_attribution("nope")


def test_default_adapter_table():
    assert ADAPTERS["kww_technikkatalog"] is KWWTechnikkatalogAdapter


@pytest.fixture
def oep_down(monkeypatch, stub):
    """Stub adapter with two functions; ``load_cost_functions`` fails for "oep"."""
    adapter = stub([_function("T"), _function("U")])
    real = sources.load_cost_functions

    def load(catalog="kww_technikkatalog", source="auto", **kwargs):
        if source == "oep":
            raise OEPUnavailable("synthetic outage")
        return real(catalog, source, **kwargs)

    monkeypatch.setattr(sources, "load_cost_functions", load)
    return adapter


def test_load_collection_snapshot():
    collection = load_collection([("kww_technikkatalog", "snapshot")])
    assert isinstance(collection, CostFunctionCollection)
    [info] = collection.origins()
    assert info.name == "kww_technikkatalog:snapshot"
    assert info.kind == "catalog"
    assert info.failed is False
    assert info.attribution and info.attribution["title"]
    assert info.label.endswith("(snapshot)")
    assert len(collection) > 0
    assert len(collection.registry(info.name)) == len(collection)


def test_load_collection_keeps_going_when_one_origin_fails(oep_down):
    collection = load_collection(
        [CatalogSpec("kww_technikkatalog", "oep"), ("kww_technikkatalog", "snapshot")]
    )
    first, second = collection.origins()
    assert first.name == "kww_technikkatalog:oep"
    assert first.failed is True
    assert len(collection.registry(first.name)) == 0
    assert "synthetic outage" in first.message
    assert second.name == "kww_technikkatalog:snapshot"
    assert second.failed is False
    assert second.label == "Stub catalog (snapshot)"
    assert len(collection.registry(second.name)) == 2
    assert len(collection) == 2


def test_load_collection_auto_names_the_reading_used(oep_down):
    collection = load_collection([("kww_technikkatalog", "auto")])
    [info] = collection.origins()
    assert info.name == "kww_technikkatalog:snapshot"
    assert info.failed is False
    assert len(collection) == 2


def test_load_collection_skips_an_origin_already_loaded(oep_down):
    collection = load_collection([("kww_technikkatalog", "auto")])
    again = load_collection(
        [("kww_technikkatalog", "snapshot"), ("kww_technikkatalog", "auto")],
        collection=collection,
    )
    assert again is collection
    assert [info.name for info in collection.origins()] == [
        "kww_technikkatalog:snapshot"
    ]
    assert len(collection) == 2


def test_load_collection_unknown_catalog_raises():
    with pytest.raises(ValueError, match="unknown catalog"):
        load_collection([("no_such_catalog", "snapshot")])
    with pytest.raises(ValueError, match="web"):
        load_collection([("kww_technikkatalog", "web")])


def test_catalog_spec_name():
    assert CatalogSpec().name() == "kww_technikkatalog:auto"
    assert CatalogSpec("kww_technikkatalog", "oep").name() == "kww_technikkatalog:oep"


@pytest.mark.network
@pytest.mark.skipif(
    os.environ.get("ETC_NETWORK_TESTS") != "1",
    reason="set ETC_NETWORK_TESTS=1 to read the Open Energy Platform",
)
def test_oep_and_snapshot_compare():
    collection = load_collection(
        [("kww_technikkatalog", "oep"), ("kww_technikkatalog", "snapshot")]
    )
    oep, snapshot = (info.name for info in collection.origins())
    result = collection.compare(oep, snapshot)
    parts = (result.equal, result.different, result.only_first, result.only_second)
    assert all(isinstance(part, tuple) for part in parts)
    keys = {ref.key for ref in collection.refs()}
    assert sum(len(part) for part in parts) == len(keys)


def test_public_names():
    for name in sources.__all__:
        assert getattr(sources, name) is not None, name
    assert {
        "load_collection",
        "CatalogSpec",
        "load_cost_functions",
        "catalog_attribution",
        "ADAPTERS",
        "ConversionError",
        "OEPClient",
        "OEPUnavailable",
        "KWWTechnikkatalogAdapter",
        "ConversionIssue",
        "ConversionResult",
        "CatalogAdapter",
    } <= set(sources.__all__)


def test_load_collection_replaces_a_failed_origin(monkeypatch, stub):
    stub([_function("T"), _function("U")])
    real = sources.load_cost_functions
    down = {"oep": True}

    def load(catalog="kww_technikkatalog", source="auto", **kwargs):
        if source == "oep" and down["oep"]:
            raise OEPUnavailable("synthetic outage")
        return real(catalog, "snapshot" if source == "oep" else source, **kwargs)

    monkeypatch.setattr(sources, "load_cost_functions", load)
    collection = load_collection([("kww_technikkatalog", "oep")])
    assert collection.info("kww_technikkatalog:oep").failed is True
    down["oep"] = False
    load_collection([("kww_technikkatalog", "oep")], collection=collection)
    info = collection.info("kww_technikkatalog:oep")
    assert info.failed is False and len(collection) == 2
    assert [o.name for o in collection.origins()] == ["kww_technikkatalog:oep"]
