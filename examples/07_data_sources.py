"""Cost functions from a catalog.

Loads the packaged snapshot of the KWW Technikkatalog (offline), reads the
conversion issues through the catalog adapter, and shows how the OEP client
and its errors are handled without calling the network.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

# %% Imports
from typing import get_args

from energy_technology_catalogs.costs import CostFunctionRegistry
from energy_technology_catalogs.sources import (
    ADAPTERS,
    CatalogAdapter,
    ConversionError,
    ConversionIssue,
    ConversionResult,
    KWWTechnikkatalogAdapter,
    OEPClient,
    OEPUnavailable,
    SourceMode,
    catalog_attribution,
    load_cost_functions,
)


# %% SourceMode and ADAPTERS: the read modes and the known catalogs
get_args(SourceMode), sorted(ADAPTERS)

# %% load_cost_functions: the snapshot in the package, no network access
registry = load_cost_functions(source="snapshot")
len(registry)

# %% Technologies, sources and years of the loaded registry (counts and names)
(
    len(registry.technologies()),
    registry.sources(),
    registry.investment_years(),
    sorted(registry.technologies())[:5],
)

# %% load_cost_functions with issues: collect the conversion issues in a list
collected: list[ConversionIssue] = []
load_cost_functions(source="snapshot", issues=collected)
len(collected)

# %% catalog_attribution: license and the text to show with catalog data
attribution = catalog_attribution("kww_technikkatalog")
attribution["license"], attribution["attribution"]

# %% load_cost_functions with registry: add to an existing registry
own = CostFunctionRegistry()
same = load_cost_functions(source="snapshot", registry=own)
same is own, len(own) == len(registry)

# %% KWWTechnikkatalogAdapter: fetch the raw rows, then convert them
adapter: CatalogAdapter = ADAPTERS["kww_technikkatalog"]()
raw = adapter.fetch("snapshot")
raw.shape  # rows, columns

# %% ConversionResult: functions and issues of one conversion
result: ConversionResult = KWWTechnikkatalogAdapter().to_cost_functions(raw)
len(result.functions), len(result.issues), len(result.errors())

# %% ConversionIssue: severity and message of the first issues, if there are any
issues: list[ConversionIssue] = result.issues[:3]
[(i.severity, i.technology, i.parameter) for i in issues]

# %% load_cost_functions with strict=True: errors raise ConversionError
try:
    load_cost_functions(source="snapshot", strict=True)
    outcome = "no error issues"
except ConversionError as error:
    outcome = f"ConversionError: {str(error)[:80]}"
outcome

# %% OEPClient: constructed without a request; the network is used by rows()
client = OEPClient(timeout_s=10.0, retries=0)
client.base_url, client.timeout_s, client.retries

# %% OEPUnavailable: the pattern for reading the OEP, guarded against the network
use_network = False  # set to True to read the OEP
try:
    if not use_network:
        raise OEPUnavailable("network not used in this example")
    registry_oep = load_cost_functions(source="oep")
    status = f"{len(registry_oep)} functions from the OEP"
except OEPUnavailable as error:
    registry_oep = load_cost_functions(source="snapshot")  # fall back to the snapshot
    status = f"OEP unavailable ({error}); {len(registry_oep)} functions from snapshot"
status
