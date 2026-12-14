"""Plots of cost functions.

The sub-package turns cost functions into curves (plain arrays) and plotly
figures. It needs the optional dependencies of the ``viz`` extra::

    pip install energy-technology-catalogs[viz]

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

from energy_technology_catalogs.costs.core import currency_label
from energy_technology_catalogs.costs.viz.colors import assign_styles, style_sequence
from energy_technology_catalogs.costs.viz.curves import (
    Curve,
    CurveSettings,
    compute_curves,
    curves_to_frame,
    probe,
)
from energy_technology_catalogs.costs.viz.figures import (
    PlotSettings,
    build_figure,
    plot_cost_functions,
    plot_fit,
    plot_fixed_om,
    plot_price_index,
)
from energy_technology_catalogs.costs.viz.static import (
    static_payload,
    write_static_explorer,
)


__all__ = [
    "CurveSettings",
    "Curve",
    "compute_curves",
    "probe",
    "curves_to_frame",
    "PlotSettings",
    "build_figure",
    "plot_cost_functions",
    "plot_fixed_om",
    "plot_fit",
    "plot_price_index",
    "currency_label",
    "assign_styles",
    "style_sequence",
    "static_payload",
    "write_static_explorer",
]
