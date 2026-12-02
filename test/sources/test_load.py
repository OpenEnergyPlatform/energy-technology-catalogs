"""Tests of the cost function loader.

Adapters are replaced by stubs with synthetic results, except in the
fallback test, which runs the real adapter on synthetic rows.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

import logging
from pathlib import Path
from unittest.mock import Mock

import pytest

import energy_technology_catalogs.sources as sources
from energy_technology_catalogs.costs import (
    CostBasis,
    CostFunction,
    CostFunctionRegistry,
    PowerLaw,
    TechnologyType,
)
from energy_technology_catalogs.sources import (
    ADAPTERS,
    ConversionError,
    ConversionIssue,
    ConversionResult,
    KWWTechnikkatalogAdapter,
    OEPUnavailable,
    catalog_attribution,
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


def test_public_names():
    for name in sources.__all__:
        assert getattr(sources, name) is not None, name
    assert {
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
