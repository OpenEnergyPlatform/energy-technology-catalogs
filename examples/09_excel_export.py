"""Excel workbook with live formulas.

Writes cost functions into a workbook that recalculates in Excel or
LibreOffice without Python: the user edits sizes, the target price year
and the switches on the sheet ``Inputs`` and reads cost, uncertainty band
and fixed operation and maintenance cost on the sheet ``Evaluation``. All
numbers are invented.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

# %% Imports
import tempfile
from pathlib import Path

import openpyxl

from energy_technology_catalogs.costs import (
    Constant,
    CostFunction,
    DistributionKind,
    PiecewiseLinear,
    PowerLaw,
    PriceIndex,
    TechnologyType,
)
from energy_technology_catalogs.costs.export import (
    FORM_FORMULAS,
    export_workbook,
    form_formula,
    quantile_formula,
    workbook_bytes,
)


# %% Two invented functions: a power law in EUR/kW and a tabulated one
heat_pump = CostFunction(
    technology="Heat pump, air",
    source="Example study A",
    technology_type=TechnologyType.HEAT_PUMP,
    size_unit="kW",
    investment_year=2025,
    size_min=10.0,
    size_max=1000.0,
    form=PowerLaw(0.0, 3000.0, -0.25),  # EUR/kW, gross
    fixed_om=PiecewiseLinear.from_points([10, 100, 1000], [40, 25, 15]),  # EUR/(kW a)
    installation_included=True,
    installation_share=Constant(0.3),
    tax_rate=0.19,
    uncertainty_lower=-0.2,
    uncertainty_upper=0.2,
    price_year=2022,
)
boiler = CostFunction(
    technology="Gas boiler",
    source="Example study A",
    technology_type=TechnologyType.GAS_BOILER,
    size_unit="kW",
    investment_year=2025,
    size_min=10.0,
    size_max=1000.0,
    form=PiecewiseLinear.from_points([10, 100, 1000], [400, 180, 90]),  # EUR/kW
    price_year=2024,
)
index = PriceIndex({2022: 0.10, 2023: 0.01, 2024: 0.02, 2025: 0.02})

# %% export_workbook: write the workbook, prices adjusted to 2025
folder = tempfile.TemporaryDirectory()
path = export_workbook(
    [heat_pump, boiler],
    Path(folder.name) / "cost_functions.xlsx",
    target_year=2025,
    price_index=index,
    quantiles=(0.05, 0.95),
    attribution={
        "title": "Example study A",
        "license": "CC-BY-4.0",
        "attribution": "Data: Example study A (invented)",
        "url": "https://example.org",
    },
)
path.name

# %% The sheets of the workbook
workbook = openpyxl.load_workbook(path)
workbook.sheetnames

# %% Sheet Evaluation: one live formula per value (shown here as text)
evaluation = workbook["Evaluation"]
[cell.value for cell in evaluation[1]], evaluation.max_row

# %% Change an input from Python; Excel recalculates when the file is opened
inputs = workbook["Inputs"]
[(row[0].value, row[1].value) for row in inputs.iter_rows(min_row=1, max_row=12)]

# %% workbook_bytes: the same workbook in memory, e.g. for a download
content = workbook_bytes([heat_pump, boiler], target_year=2025, price_index=index)
len(content) // 1024  # size in kB

# %% form_formula: the Excel expression of a form for given cells
form_formula("power_law", "D5", ["$R$2", "$S$2", "$T$2"])

# %% form_formula for a tabulated form: interpolation over two cell ranges
form_formula(
    "piecewise_linear", "D5", [], table=("Tables!$B$2:$D$2", "Tables!$B$3:$D$3")
)

# %% FORM_FORMULAS: one builder per form kind
sorted(FORM_FORMULAS)

# %% quantile_formula: the quantile of a distribution as an Excel expression
quantile_formula(DistributionKind.UNIFORM, "Inputs!$B$6", ["$X$2", "$Y$2", "$Z$2"])

# %% Clean up the temporary folder
workbook.close()
folder.cleanup()
