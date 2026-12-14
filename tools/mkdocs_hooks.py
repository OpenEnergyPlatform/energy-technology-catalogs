"""MkDocs hook: add the static cost function explorer to the built site.

After the documentation is built, the hook writes two files into
``<site_dir>/explorer/``:

- ``index.html``: the static explorer of the cost functions of the packaged
  catalog snapshot (plotly.js from the CDN),
- ``cost_functions.xlsx``: the workbook with live formulas of the same
  functions, linked from the page.

Both are generated from the package at build time, so nothing generated is
kept in the repository. The hook is registered in ``mkdocs.yml`` (``hooks``)
and needs the dependencies of ``requirements.txt``.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any


# the documentation job installs the requirements, not the package itself
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

logger = logging.getLogger("mkdocs.hooks.explorer")

CATALOG = "kww_technikkatalog"
FOLDER = "explorer"
WORKBOOK = "cost_functions.xlsx"


def write_explorer(site_dir: str | Path) -> tuple[Path, Path]:
    """Write the static explorer and its workbook into a site folder.

    :param site_dir: Folder of the built site.
    :return: Paths of the page and the workbook.
    """
    from energy_technology_catalogs.costs.export import export_workbook
    from energy_technology_catalogs.costs.viz import write_static_explorer
    from energy_technology_catalogs.sources import (
        catalog_attribution,
        load_cost_functions,
    )

    folder = Path(site_dir) / FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    functions = list(load_cost_functions(CATALOG, "snapshot"))
    attribution = catalog_attribution(CATALOG)
    text = f"{attribution['attribution']} License: {attribution['license']}."
    workbook = export_workbook(
        functions,
        folder / WORKBOOK,
        attribution={source: text for source in {f.source for f in functions}},
    )
    page = write_static_explorer(
        functions,
        folder / "index.html",
        title="Cost function explorer",
        include_plotlyjs="cdn",
        workbook_href=WORKBOOK,
        attribution=attribution,
    )
    logger.info("Static explorer with %d cost functions written.", len(functions))
    return page, workbook


def on_post_build(config: Any, **kwargs: Any) -> None:
    """MkDocs event: the site is built, add the explorer to it."""
    write_explorer(config["site_dir"])
