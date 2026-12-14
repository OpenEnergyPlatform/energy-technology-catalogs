"""Interactive explorer of cost functions (Dash app).

Start it with ``python -m energy_technology_catalogs.costs.viz.explorer`` or
build the app with :func:`create_app`. It needs the optional dependencies of
the ``viz`` extra.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT

Ported from the Uni Kassel cost function module v3.0.0 and extended by
fixed operation and maintenance cost, several data origins, fitting,
calibration and exports.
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

    The app keeps no state of its own: the selection, the settings, the
    ticked catalog origins and the functions a user adds live in the
    browser session; each catalog origin is loaded once per process and
    only read. Several origins can be loaded side by side and compared.

    :param registry: Cost functions to explore; they form the origin
        "Functions passed to the app" and no catalog origin is ticked at the
        start (the user may tick them on the data tab). None starts with
        the catalog origins of ``source``.
    :param source: Catalog origin ticked at the start: ``"auto"`` (the
        Open Energy Platform, the packaged snapshot if it is unavailable;
        decided when the app is built), ``"oep"``, ``"snapshot"`` or
        ``"none"``. Ignored with ``registry``.
    :return: Dash app; start it with ``app.run()``. It binds to
        ``127.0.0.1`` unless a host is passed.
    :raises ValueError: For an unknown ``source``.
    """
    if source not in state.SOURCE_CHOICES:
        raise ValueError(
            f"source must be one of {', '.join(state.SOURCE_CHOICES)}, got {source!r}."
        )
    origins = [] if registry is not None else state.default_origins(source)
    app = Dash(
        __name__,
        assets_folder=str(Path(__file__).parent / "assets"),
        title="Cost function explorer",
        update_title=None,
    )
    app.layout = layout.build_layout(origins)
    callbacks.register(app, registry)
    return app
