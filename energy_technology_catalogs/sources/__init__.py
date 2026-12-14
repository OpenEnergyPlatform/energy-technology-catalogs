"""Access to the data of energy technology catalogs.

Reads catalog tables from the Open Energy Platform (OEP) or from a snapshot
in the package and converts them into the data model of the package.
:func:`load_cost_functions` is the entry point: it picks the adapter of a
catalog from :data:`ADAPTERS`, reads the rows, converts them into cost
functions and adds them to a
:class:`~energy_technology_catalogs.costs.CostFunctionRegistry`.
:func:`load_collection` loads one or more catalog readings as origins of a
:class:`~energy_technology_catalogs.costs.CostFunctionCollection`, e.g. the
OEP table and the snapshot side by side.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import cast, get_args

from energy_technology_catalogs.costs.collection import (
    CostFunctionCollection,
    OriginInfo,
)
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


_READING_LABELS: dict[str, str] = {"oep": "OEP", "snapshot": "snapshot"}
"""Label suffix of an origin by the reading it was loaded from."""


@dataclass(frozen=True)
class CatalogSpec:
    """Request to load a catalog as an origin of a collection.

    :param catalog: Catalog name, a key of :data:`ADAPTERS`.
    :param source: ``"oep"``, ``"snapshot"`` or ``"auto"`` (the OEP, the
        snapshot if the OEP is unavailable).
    """

    catalog: str = "kww_technikkatalog"
    source: SourceMode = "auto"

    def name(self) -> str:
        """Return ``"<catalog>:<source>"``; with ``"auto"`` not an origin name."""
        return f"{self.catalog}:{self.source}"


def _check_spec(spec: CatalogSpec | tuple[str, str]) -> CatalogSpec:
    """Convert a spec and check catalog and source.

    :raises ValueError: For an unknown catalog or source.
    """
    if not isinstance(spec, CatalogSpec):
        catalog, source = spec
        spec = CatalogSpec(catalog, cast(SourceMode, source))  # checked below
    if spec.catalog not in ADAPTERS:
        raise ValueError(
            f"unknown catalog {spec.catalog!r}; "
            f"known catalogs: {', '.join(sorted(ADAPTERS))}"
        )
    if spec.source not in get_args(SourceMode):
        raise ValueError(
            f"source must be one of {', '.join(get_args(SourceMode))}, "
            f"got {spec.source!r}"
        )
    return spec


def _read(catalog: str, reading: SourceMode) -> tuple[CostFunctionRegistry, int]:
    """Load one reading of a catalog; return the functions and the issue count."""
    issues: list[ConversionIssue] = []
    # looked up at call time, so tests can replace the module attribute
    registry = load_cost_functions(catalog, reading, issues=issues)
    return registry, len(issues)


def _load_origin(
    catalog: str, readings: tuple[SourceMode, ...], collection: CostFunctionCollection
) -> None:
    """Add the first reading of ``readings`` that loads; a failed origin else.

    A reading after the first is tried only if the one before raised
    :class:`OEPUnavailable`. An origin whose name is already in
    ``collection`` is not added again, unless it is a failed one: a reading
    that loads now replaces it.
    """
    attribution = catalog_attribution(catalog)
    title = attribution.get("title", catalog)
    notes: list[str] = []
    for i, reading in enumerate(readings):
        name = f"{catalog}:{reading}"
        label = f"{title} ({_READING_LABELS[reading]})"
        try:
            registry, n_issues = _read(catalog, reading)
        except OEPUnavailable as error:
            reason = f"OEP unavailable: {error}"
            if i + 1 < len(readings):
                logger.warning("%s: %s; reading the snapshot.", catalog, reason)
                notes.append(f"{reason}; read the snapshot instead.")
                continue
        except Exception as error:  # a failing origin must not stop the others
            reason = f"{type(error).__name__}: {error}"
        else:
            known = {info.name: info for info in collection.origins()}
            if name in known:
                if not known[name].failed:
                    logger.info("Origin '%s' is already loaded; skipped.", name)
                    return
                # an earlier attempt failed: the reading replaces its entry
                collection.remove_origin(name)
            message = " ".join(
                [
                    f"Loaded {len(registry)} cost functions "
                    f"(conversion notes: {n_issues}).",
                    *notes,
                ]
            )
            collection.add_origin(
                OriginInfo(
                    name=name,
                    label=label,
                    kind="catalog",
                    attribution=attribution,
                    n_issues=n_issues,
                    message=message,
                ),
                registry,
            )
            return
        logger.warning("Loading origin '%s' failed: %s", name, reason)
        if name not in {info.name for info in collection.origins()}:
            collection.add_origin(
                OriginInfo(
                    name=name,
                    label=label,
                    kind="catalog",
                    attribution=attribution,
                    message=" ".join([*notes, f"Loading failed: {reason}"]),
                    failed=True,
                )
            )
        return


def load_collection(
    specs: Iterable[CatalogSpec | tuple[str, str]] = (CatalogSpec(),),
    collection: CostFunctionCollection | None = None,
) -> CostFunctionCollection:
    """Load catalogs as origins of a collection of cost functions.

    Each spec becomes one origin named after the reading used,
    ``"<catalog>:oep"`` or ``"<catalog>:snapshot"``, labelled
    ``"<title> (OEP)"`` or ``"<title> (snapshot)"``. ``"auto"`` tries the OEP
    and, if it is unavailable, the snapshot. An origin that fails to load is
    added without functions, with ``failed=True`` and the reason in its
    ``message``; it does not stop the other specs. An origin that is loaded
    in the collection is skipped, and ``"auto"`` is skipped if a loaded
    reading of the catalog is present; a failed origin is tried again and
    replaced if the reading loads now.

    :param specs: Catalogs to load, as :class:`CatalogSpec` or
        ``(catalog, source)`` tuples.
    :param collection: Collection the origins are added to; a new one if
        None.
    :return: The collection.
    :raises ValueError: For an unknown catalog or source (checked for all
        specs before anything is loaded).
    """
    checked = [_check_spec(spec) for spec in specs]
    target = collection if collection is not None else CostFunctionCollection()
    for spec in checked:
        present = {info.name: info for info in target.origins()}
        if spec.source == "auto":
            readings: tuple[SourceMode, ...] = ("oep", "snapshot")
            if any(
                f"{spec.catalog}:{r}" in present
                and not present[f"{spec.catalog}:{r}"].failed
                for r in readings
            ):
                logger.info("Catalog '%s' is already loaded; skipped.", spec.catalog)
                continue
        else:
            readings = (spec.source,)
            if spec.name() in present and not present[spec.name()].failed:
                logger.info("Origin '%s' is already loaded; skipped.", spec.name())
                continue
        _load_origin(spec.catalog, readings, target)
    return target


__all__ = [
    "ADAPTERS",
    "CatalogSpec",
    "load_collection",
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
