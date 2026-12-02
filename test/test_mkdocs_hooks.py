"""Test of the documentation build hook in ``tools/``.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

import importlib.util
from pathlib import Path

from openpyxl import load_workbook

from energy_technology_catalogs.sources import catalog_attribution


HOOK = Path(__file__).resolve().parents[1] / "tools" / "mkdocs_hooks.py"


def _load():
    spec = importlib.util.spec_from_file_location("mkdocs_hooks", HOOK)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_post_build_writes_explorer_and_workbook(tmp_path):
    hooks = _load()
    hooks.on_post_build({"site_dir": str(tmp_path)})
    page = tmp_path / "explorer" / "index.html"
    workbook = tmp_path / "explorer" / "cost_functions.xlsx"
    assert page.is_file() and workbook.is_file()
    text = page.read_text(encoding="utf-8")
    assert 'href="cost_functions.xlsx"' in text
    assert "https://cdn.plot.ly/plotly-" in text
    # plotly.js is linked, not embedded: the page stays small
    assert page.stat().st_size < 2_000_000
    license_name = catalog_attribution()["license"]
    assert license_name in text
    book = load_workbook(workbook, read_only=True)
    assert "Evaluation" in book.sheetnames
    readme = " ".join(
        str(cell) for row in book["README"].iter_rows(values_only=True) for cell in row
    )
    assert license_name in readme
    book.close()
