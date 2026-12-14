"""Common types of the catalog adapters.

An adapter reads the raw rows of one catalog table (from the Open Energy
Platform or from a snapshot in the package) and converts them into
:class:`~energy_technology_catalogs.costs.CostFunction` objects. Problems in
the data do not raise: they are returned as :class:`ConversionIssue` objects
next to the functions that could be built.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol, TypeAlias

import pandas as pd

from energy_technology_catalogs.costs.core import CostFunction


Severity: TypeAlias = Literal["info", "warning", "error"]
"""Severity of a conversion issue.

``info``: a documented fallback was used (e.g. a fitted form); ``warning``:
the result is built but deserves a look (e.g. a support point deviates from
the function); ``error``: no function was built for the technology.
"""

SourceMode: TypeAlias = Literal["oep", "snapshot", "auto"]
"""Where an adapter reads its rows: the OEP, the packaged snapshot, or the
OEP with the snapshot as fallback."""


@dataclass(frozen=True)
class ConversionIssue:
    """A problem found while converting catalog rows.

    :param technology: Technology concerned (name used in the cost
        functions, or the catalog's name if it is not mapped).
    :param parameter: Canonical parameter key concerned, ``""`` if none.
    :param uid: ``uid`` of the catalog row concerned, ``""`` if none.
    :param message: Description of the problem and of what was done.
    :param severity: ``"info"``, ``"warning"`` or ``"error"``.
    """

    technology: str
    parameter: str
    uid: str
    message: str
    severity: Severity


@dataclass(frozen=True)
class ConversionResult:
    """Cost functions and issues of one conversion.

    :param functions: Cost functions that were built.
    :param issues: Issues found, in the order they were found.
    """

    functions: list[CostFunction] = field(default_factory=list)
    issues: list[ConversionIssue] = field(default_factory=list)

    def errors(self) -> list[ConversionIssue]:
        """Return the issues of severity ``"error"``.

        :return: Error issues, in the order they were found.
        """
        return [issue for issue in self.issues if issue.severity == "error"]


class CatalogAdapter(Protocol):
    """Interface of an adapter for one catalog table.

    :ivar name: Short name of the catalog, key of the loader's adapter table.
    :ivar table: Name of the table on the OEP.
    :ivar snapshot_path: Path of the snapshot file in the package.
    :ivar attribution: ``title``, ``license`` (SPDX identifier),
        ``attribution`` (text to show with the data) and ``url`` of the
        catalog.
    """

    name: str
    table: str
    snapshot_path: Path
    attribution: Mapping[str, str]

    def fetch(self, source: SourceMode = "auto") -> pd.DataFrame:
        """Read the raw rows of the catalog table.

        :param source: ``"oep"``, ``"snapshot"`` or ``"auto"`` (OEP, snapshot
            if the OEP is unavailable).
        :return: Raw rows, all values as text or ``None``.
        """
        ...

    def to_cost_functions(self, raw: pd.DataFrame) -> ConversionResult:
        """Convert raw rows into cost functions.

        :param raw: Raw rows as returned by :meth:`fetch`.
        :return: Functions and issues.
        """
        ...
