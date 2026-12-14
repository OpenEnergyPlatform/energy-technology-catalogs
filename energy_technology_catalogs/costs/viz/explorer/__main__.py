"""Command line start of the cost function explorer.

``python -m energy_technology_catalogs.costs.viz.explorer --source snapshot``

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from energy_technology_catalogs.costs.viz.explorer import create_app, state


def build_parser() -> argparse.ArgumentParser:
    """Argument parser of the explorer command."""
    parser = argparse.ArgumentParser(
        prog="python -m energy_technology_catalogs.costs.viz.explorer",
        description="Explore, compare, fit and export cost functions in the browser.",
    )
    parser.add_argument(
        "--source",
        choices=state.SOURCE_CHOICES,
        default="auto",
        help="catalog data ticked at the start: the Open Energy Platform "
        "with the packaged snapshot as fallback (auto), one of the two, or none",
    )
    parser.add_argument("--host", default="127.0.0.1", help="address to bind to")
    parser.add_argument("--port", type=int, default=8050, help="port of the server")
    parser.add_argument(
        "--debug", action="store_true", help="Dash debug mode with reloading"
    )
    return parser


def main(arguments: Sequence[str] | None = None) -> None:
    """Start the explorer server.

    :param arguments: Command line arguments; None reads ``sys.argv``.
    """
    options = build_parser().parse_args(arguments)
    app = create_app(source=options.source)
    app.run(host=options.host, port=options.port, debug=options.debug)


if __name__ == "__main__":
    main()
