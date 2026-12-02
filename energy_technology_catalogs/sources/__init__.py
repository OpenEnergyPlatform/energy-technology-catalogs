"""Access to the data of energy technology catalogs.

Reads catalog tables from the Open Energy Platform (OEP) or from a snapshot
in the package and converts them into the data model of the package.
:func:`load_cost_functions` is the entry point: it picks the adapter of a
catalog from :data:`ADAPTERS`, reads the rows, converts them into cost
functions and adds them to a
:class:`~energy_technology_catalogs.costs.CostFunctionRegistry`.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import get_args

from energy_technology_catalogs.costs.registry import CostFunctionRegistry
from energy_technology_catalogs.sources.base import (
    CatalogAdapter,
    ConversionIssue,
    ConversionResult,
    Severity,
    SourceMode,
)
from energy_technology_catalogs.sources.kww_technikkatalog import (
    KWWTechnikkatalogAdapter,
)
from energy_technology_catalogs.sources.oep import OEPClient, OEPUnavailable


logger = logging.getLogger(__name__)

ADAPTERS: dict[str, Callable[[], CatalogAdapter]] = {
    "kww_technikkatalog": KWWTechnikkatalogAdapter,
}
"""Adapter factory by catalog name."""

_LOG_LEVELS: dict[Severity, int] = {
    "error": logging.ERROR,
    "warning": logging.WARNING,
    "info": logging.DEBUG,
}
"""Logging level of the issues by severity."""


class ConversionError(ValueError):
    """Error issues of a conversion with ``strict=True``."""


def _describe(issue: ConversionIssue) -> str:
    """One-line description of an issue."""
    where = ", ".join(part for part in (issue.parameter, issue.uid) if part)
    return f"{issue.technology}{f' ({where})' if where else ''}: {issue.message}"


def load_cost_functions(
    catalog: str = "kww_technikkatalog",
    source: SourceMode = "auto",
    registry: CostFunctionRegistry | None = None,
    strict: bool = False,
    issues: list[ConversionIssue] | None = None,
) -> CostFunctionRegistry:
    """Load the cost functions of a catalog.

    Every issue of the conversion is logged (error as ERROR, warning as
    WARNING, info as DEBUG) and appended to ``issues`` if a list is given.

    :param catalog: Catalog name, a key of :data:`ADAPTERS`.
    :param source: ``"oep"`` (read the OEP), ``"snapshot"`` (read the
        snapshot in the package) or ``"auto"`` (the OEP, the snapshot with a
        logged warning if the OEP is unavailable).
    :param registry: Registry the functions are added to; a new one if
        ``None``.
    :param strict: Raise instead of skipping technologies with error issues.
    :param issues: List that receives the issues of the conversion, e.g. to
        show them in a user interface.
    :return: The registry with the added functions.
    :raises ValueError: For an unknown catalog or source, or if a function
        key is already in ``registry``.
    :raises ConversionError: With ``strict`` if the conversion has error
        issues; nothing is added then.
    :raises OEPUnavailable: With ``source="oep"`` if the OEP cannot be read.
    """
    if catalog not in ADAPTERS:
        raise ValueError(
            f"unknown catalog {catalog!r}; known catalogs: {', '.join(sorted(ADAPTERS))}"
        )
    if source not in get_args(SourceMode):
        raise ValueError(
            f"source must be one of {', '.join(get_args(SourceMode))}, got {source!r}"
        )
    adapter = ADAPTERS[catalog]()
    result = adapter.to_cost_functions(adapter.fetch(source))
    if issues is not None:
        issues.extend(result.issues)
    for issue in result.issues:
        logger.log(_LOG_LEVELS[issue.severity], "%s: %s", catalog, _describe(issue))
    errors = result.errors()
    if strict and errors:
        raise ConversionError(
            f"{len(errors)} error issue(s) in catalog {catalog!r}: "
            + "; ".join(_describe(issue) for issue in errors)
        )
    target = registry if registry is not None else CostFunctionRegistry()
    target.extend(result.functions)
    return target


def catalog_attribution(catalog: str = "kww_technikkatalog") -> dict[str, str]:
    """Title, license and attribution text of a catalog.

    Show the attribution wherever catalog data or cost functions derived
    from them are passed on (figures, exported files, reports).

    :param catalog: Catalog name, a key of :data:`ADAPTERS`.
    :return: ``title``, ``license`` (SPDX identifier), ``attribution`` (text
        prescribed by the rights holder) and ``url`` of the catalog table.
    :raises ValueError: For an unknown catalog.
    """
    if catalog not in ADAPTERS:
        raise ValueError(
            f"unknown catalog {catalog!r}; known catalogs: {', '.join(sorted(ADAPTERS))}"
        )
    return dict(ADAPTERS[catalog]().attribution)


__all__ = [
    "ADAPTERS",
    "catalog_attribution",
    "CatalogAdapter",
    "ConversionError",
    "ConversionIssue",
    "ConversionResult",
    "KWWTechnikkatalogAdapter",
    "OEPClient",
    "OEPUnavailable",
    "SourceMode",
    "load_cost_functions",
]
