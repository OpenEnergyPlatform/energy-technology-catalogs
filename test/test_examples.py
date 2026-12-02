"""Tests that the usage examples run and cover the public API.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

import importlib
import re
import runpy
from pathlib import Path

import pytest


EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"
EXAMPLES = sorted(EXAMPLES_DIR.glob("*.py"))

PUBLIC_METHODS = (
    "calculate_cost",
    "calculate_fixed_om",
    "scaled",
    "with_form",
    "to_dict",
    "from_dict",
    "cost_quantiles",
    "sample_cost",
    "from_bounds",
    "factor",
    "adjust_function",
    "adjust_cost",
    "from_file",
    "from_index_values",
    "filter",
    "add",
    "extend",
    "replace",
    "remove",
    "get",
    "load",
    "save",
    "from_points",
    "with_parameters",
    "plot",
)


def _all_sources() -> str:
    return "\n".join(path.read_text(encoding="utf-8") for path in EXAMPLES)


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda path: path.name)
def test_example_runs(path, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(path), run_name="example")


@pytest.mark.parametrize(
    "module_name",
    [
        "energy_technology_catalogs.costs",
        "energy_technology_catalogs.sources",
        "energy_technology_catalogs.costs.viz",
        "energy_technology_catalogs.costs.export",
    ],
)
def test_every_public_name_has_an_example(module_name):
    module = importlib.import_module(module_name)
    text = _all_sources()
    missing = [
        name
        for name in module.__all__
        if not re.search(rf"\b{re.escape(name)}\b", text)
    ]
    assert not missing, f"{module_name}: no example uses {missing}"


def test_public_methods_have_examples():
    text = _all_sources()
    missing = [
        name
        for name in PUBLIC_METHODS
        if not re.search(rf"\.{re.escape(name)}\(", text)
    ]
    assert not missing, f"no example calls the methods {missing}"
