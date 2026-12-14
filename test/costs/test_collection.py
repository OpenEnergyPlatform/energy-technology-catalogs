"""Tests of the collection of cost functions from several origins.

All numbers are invented.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

from typing import Any

import pytest

from energy_technology_catalogs.costs import (
    CostFunction,
    CostFunctionCollection,
    CostFunctionRegistry,
    FunctionRef,
    OriginComparison,
    OriginInfo,
    PowerLaw,
    TechnologyType,
)


def make_function(**overrides) -> CostFunction:
    """Synthetic cost function for 10 to 1000 kW; ``overrides`` replace fields."""
    fields: dict[str, Any] = dict(
        technology="test_heat_pump",
        source="synthetic A",
        technology_type=TechnologyType.HEAT_PUMP,
        size_unit="kW",
        investment_year=2025,
        size_min=10.0,
        size_max=1000.0,
        form=PowerLaw(0.0, 3000.0, -0.25),
        price_year=2020,
    )
    fields.update(overrides)
    return CostFunction(**fields)


def _two_origins() -> tuple[CostFunctionCollection, CostFunction, CostFunction]:
    first = make_function()
    second = make_function(form=PowerLaw(0.0, 2500.0, -0.2))
    collection = CostFunctionCollection()
    collection.add_origin(OriginInfo("a", "Origin A"), [first])
    collection.add_origin(OriginInfo("b", "Origin B"), [second])
    return collection, first, second


def test_same_key_in_two_origins():
    collection, first, second = _two_origins()
    assert first.key == second.key
    assert len(collection) == 2
    refs = collection.find(first.key)
    assert refs == [FunctionRef("a", first.key), FunctionRef("b", first.key)]
    assert collection.get(refs[0]) is first
    assert collection.get(refs[1]) is second
    assert refs[0] in collection
    assert FunctionRef("c", first.key) not in collection
    assert collection.get(FunctionRef("c", first.key)) is None


def test_add_origin_rejects_used_name_and_duplicate_key():
    collection, first, _ = _two_origins()
    before = collection.origins()
    with pytest.raises(ValueError):
        collection.add_origin(OriginInfo("a", "Again"), [make_function(technology="x")])
    with pytest.raises(ValueError):
        collection.add_origin(OriginInfo("c", "Origin C"), [first, first])
    assert collection.origins() == before
    assert len(collection) == 2


def test_remove_origin():
    collection, first, second = _two_origins()
    collection.remove_origin("a")
    assert [info.name for info in collection.origins()] == ["b"]
    assert collection.find(first.key) == [FunctionRef("b", first.key)]
    assert collection.get(FunctionRef("b", first.key)) is second
    assert len(collection) == 1
    with pytest.raises(KeyError):
        collection.remove_origin("a")


def test_refs_and_items_filter_and_order():
    f1 = make_function(technology="t1")
    f2 = make_function(technology="t2")
    f3 = make_function(technology="t3")
    collection = CostFunctionCollection()
    collection.add_origin(OriginInfo("b", "Origin B"), [f2, f1])
    collection.add_origin(OriginInfo("a", "Origin A"), [f3])
    collection.add_origin(OriginInfo("empty", "Nothing", failed=True, message="x"))
    assert collection.refs() == [
        FunctionRef("b", f2.key),
        FunctionRef("b", f1.key),
        FunctionRef("a", f3.key),
    ]
    assert collection.refs(["a"]) == [FunctionRef("a", f3.key)]
    assert collection.refs(["a", "b"]) == collection.refs()
    assert collection.items(["b"]) == [
        (FunctionRef("b", f2.key), f2),
        (FunctionRef("b", f1.key), f1),
    ]
    assert [info.name for info in collection.origins()] == ["b", "a", "empty"]
    assert collection.info("empty").failed is True
    assert isinstance(collection.registry("b"), CostFunctionRegistry)
    assert list(collection.registry("b")) == [f2, f1]
    assert len(collection.registry("empty")) == 0


def test_compare():
    f1 = make_function(technology="t1")
    f2 = make_function(technology="t2")
    f3 = make_function(technology="t3")
    f4 = make_function(technology="t4")
    f2_taxed = make_function(technology="t2", tax_rate=0.07)
    collection = CostFunctionCollection()
    collection.add_origin(OriginInfo("a", "A"), [f1, f2, f3])
    collection.add_origin(OriginInfo("b", "B"), [f1, f2_taxed, f4])
    result = collection.compare("a", "b")
    assert isinstance(result, OriginComparison)
    assert result.first == "a" and result.second == "b"
    assert result.equal == (f1.key,)
    assert result.different == (f2.key,)
    assert result.only_first == (f3.key,)
    assert result.only_second == (f4.key,)
    assert result.summary() == "A and B: 1 equal, 1 different, 1 only in A, 1 only in B"


def test_function_ref_is_hashable_and_sortable():
    k1 = make_function(technology="t1").key
    k2 = make_function(technology="t2").key
    k3 = make_function(technology="t1", investment_year=2030).key
    refs = [FunctionRef("b", k1), FunctionRef("a", k2), FunctionRef("a", k3)]
    refs.append(FunctionRef("a", k1))
    assert sorted(refs) == [
        FunctionRef("a", k1),
        FunctionRef("a", k3),
        FunctionRef("a", k2),
        FunctionRef("b", k1),
    ]
    assert len({*refs, FunctionRef("b", k1)}) == 4
    assert {FunctionRef("a", k1): 1}[FunctionRef("a", k1)] == 1
