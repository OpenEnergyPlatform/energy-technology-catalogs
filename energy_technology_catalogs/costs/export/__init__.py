"""Export of cost functions to an Excel workbook with live formulas.

The workbook repeats the calculation order of
:meth:`~energy_technology_catalogs.costs.CostFunction.calculate_cost` as cell
formulas, so users without Python can change sizes, switches, the target price
year and parameters and see the cost recalculated.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

from energy_technology_catalogs.costs.export.excel import (
    export_workbook,
    workbook_bytes,
)
from energy_technology_catalogs.costs.export.formulas import (
    FORM_FORMULAS,
    form_formula,
    quantile_formula,
)


__all__ = [
    "export_workbook",
    "workbook_bytes",
    "form_formula",
    "quantile_formula",
    "FORM_FORMULAS",
]
