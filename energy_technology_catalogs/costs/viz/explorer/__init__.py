"""Interactive explorer of cost functions (Dash app).

Start it with ``python -m energy_technology_catalogs.costs.viz.explorer`` or
build the app with :func:`create_app`. It needs the optional dependencies of
the ``viz`` extra.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT

Ported from the Uni Kassel cost function module v3.0.0 and extended by
fixed operation and maintenance cost, fitting, calibration and exports.
"""

from __future__ import annotations

from pathlib import Path

from dash import Dash

from energy_technology_catalogs.costs import CostFunctionRegistry
from energy_technology_catalogs.costs.viz.explorer import callbacks, layout, state


__all__ = ["create_app"]


def create_app(
    registry: CostFunctionRegistry | None = None, source: str = "auto"
) -> Dash:
    """Build the explorer app.

    The app keeps no state of its own: the selection, the settings and the
    functions a user adds live in the browser session, the catalog is
    loaded once per process and only read.

    :param registry: Cost functions to explore instead of a catalog; they
        are offered as the source "Functions passed to the app". None
        starts with the catalog of ``source``.
    :param source: Catalog source selected at the start: ``"auto"`` (the
        Open Energy Platform, the packaged snapshot if it is unavailable),
        ``"oep"``, ``"snapshot"`` or ``"none"``. Ignored with ``registry``.
    :return: Dash app; start it with ``app.run()``. It binds to
        ``127.0.0.1`` unless a host is passed.
    :raises ValueError: For an unknown ``source``.
    """
    if source not in state.CATALOG_SOURCES:
        raise ValueError(
            f"source must be one of {', '.join(state.CATALOG_SOURCES)}, got {source!r}."
        )
    sources = list(state.CATALOG_SOURCES)
    if registry is not None:
        sources.insert(0, layout.GIVEN)
        source = layout.GIVEN
    app = Dash(
        __name__,
        assets_folder=str(Path(__file__).parent / "assets"),
        title="Cost function explorer",
        update_title=None,
    )
    app.layout = layout.build_layout(sources, source)
    callbacks.register(app, registry)
    return app
