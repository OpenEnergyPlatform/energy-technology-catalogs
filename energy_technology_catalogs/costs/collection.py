"""Cost functions from several origins.

An *origin* is where a set of cost functions was loaded from: a reading of
a catalog (from the Open Energy Platform or the snapshot in the package), a
file or a saved session. Within one origin the key
``(technology, source, investment_year)`` is unique; across origins the same
key may occur, e.g. when the OEP table and the snapshot are loaded side by
side. :class:`CostFunctionCollection` keeps one
:class:`~energy_technology_catalogs.costs.registry.CostFunctionRegistry` per
origin and addresses a function by a :class:`FunctionRef`
``(origin, key)``. :meth:`CostFunctionCollection.compare` tells which keys
two origins share and whether their functions are equal.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from energy_technology_catalogs.costs.core import CostFunction, CostFunctionKey
from energy_technology_catalogs.costs.registry import CostFunctionRegistry


logger = logging.getLogger(__name__)


@functools.total_ordering
@dataclass(frozen=True)
class FunctionRef:
    """Reference to a cost function of one origin.

    References sort by origin name, then by technology, source and
    investment year of the key.

    :param origin: Name of the origin (see :attr:`OriginInfo.name`).
    :param key: Key of the function within the origin.
    """

    origin: str
    key: CostFunctionKey

    def _sort_key(self) -> tuple[str, str, str, int]:
        return (
            self.origin,
            self.key.technology,
            self.key.source,
            self.key.investment_year,
        )

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, FunctionRef):
            return NotImplemented
        return self._sort_key() < other._sort_key()


@dataclass(frozen=True)
class OriginInfo:
    """Description of an origin of cost functions.

    :param name: Unique identifier, e.g. ``"kww_technikkatalog:oep"``.
    :param label: Display text, e.g. ``"KWW Technikkatalog (OEP)"``.
    :param kind: ``"catalog"``, ``"file"``, ``"session"`` or ``"given"``.
    :param attribution: ``title``, ``license``, ``attribution`` and ``url``
        of the data, or None.
    :param n_issues: Number of conversion issues noted while loading.
    :param message: Load status; the reason if loading failed.
    :param failed: True if loading failed; the origin then holds no
        functions.
    """

    name: str
    label: str
    kind: str = "given"
    attribution: Mapping[str, str] | None = None
    n_issues: int = 0
    message: str = ""
    failed: bool = False


@dataclass(frozen=True)
class OriginComparison:
    """Keys of two origins, grouped by whether and how they match.

    :param first: Name of the first origin.
    :param second: Name of the second origin.
    :param equal: Keys in both origins whose functions compare equal.
    :param different: Keys in both origins whose functions differ.
    :param only_first: Keys only in the first origin.
    :param only_second: Keys only in the second origin.
    :param first_label: Display text of the first origin; ``first`` if empty.
    :param second_label: Display text of the second origin; ``second`` if
        empty.
    """

    first: str
    second: str
    equal: tuple[CostFunctionKey, ...]
    different: tuple[CostFunctionKey, ...]
    only_first: tuple[CostFunctionKey, ...]
    only_second: tuple[CostFunctionKey, ...]
    first_label: str = ""
    second_label: str = ""

    def summary(self) -> str:
        """One-line summary with the labels of both origins.

        :return: e.g. ``"A and B: 12 equal, 1 different, 2 only in A,
            0 only in B"``.
        """
        a = self.first_label or self.first
        b = self.second_label or self.second
        return (
            f"{a} and {b}: {len(self.equal)} equal, {len(self.different)} different, "
            f"{len(self.only_first)} only in {a}, {len(self.only_second)} only in {b}"
        )


class CostFunctionCollection:
    """Cost functions grouped by origin; one key may occur in several origins.

    Origins keep their insertion order; within an origin the functions keep
    the order of its registry.
    """

    def __init__(self) -> None:
        self._infos: dict[str, OriginInfo] = {}
        self._registries: dict[str, CostFunctionRegistry] = {}

    # ------------------------------------------------------------------
    # Changes
    # ------------------------------------------------------------------

    def add_origin(
        self, info: OriginInfo, functions: Iterable[CostFunction] = ()
    ) -> None:
        """Add an origin with its functions; nothing is added if one fails.

        :param info: Description of the origin; its name must not be in use.
        :param functions: Functions with keys unique within the origin.
        :raises ValueError: If the name is in use or a key repeats.
        :raises TypeError: If an element is not a ``CostFunction``.
        """
        if info.name in self._infos:
            raise ValueError(f"An origin '{info.name}' is already in the collection.")
        registry = CostFunctionRegistry()
        registry.extend(functions)
        self._infos[info.name] = info
        self._registries[info.name] = registry
        logger.debug(
            "Added origin '%s' with %d cost function(s).", info.name, len(registry)
        )

    def remove_origin(self, name: str) -> None:
        """Remove an origin and its functions.

        :param name: Name of the origin.
        :raises KeyError: If no origin has this name.
        """
        if name not in self._infos:
            raise KeyError(f"No origin '{name}' is in the collection.")
        del self._infos[name]
        del self._registries[name]

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def origins(self) -> list[OriginInfo]:
        """Return the descriptions of all origins in insertion order."""
        return list(self._infos.values())

    def info(self, name: str) -> OriginInfo:
        """Return the description of an origin.

        :param name: Name of the origin.
        :raises KeyError: If no origin has this name.
        """
        return self._infos[name]

    def registry(self, name: str) -> CostFunctionRegistry:
        """Return the origin's own registry (not a copy).

        :param name: Name of the origin.
        :raises KeyError: If no origin has this name.
        """
        return self._registries[name]

    def get(self, ref: FunctionRef) -> CostFunction | None:
        """Return the referenced function, or None if there is none."""
        registry = self._registries.get(ref.origin)
        return None if registry is None else registry.get(ref.key)

    def items(
        self, origins: Iterable[str] | None = None
    ) -> list[tuple[FunctionRef, CostFunction]]:
        """Return references and functions of the given origins.

        :param origins: Names of the origins to include; all if None.
            Unknown names are ignored.
        :return: Pairs in origin order, then registry order.
        """
        wanted = None if origins is None else set(origins)
        return [
            (FunctionRef(name, function.key), function)
            for name, registry in self._registries.items()
            if wanted is None or name in wanted
            for function in registry
        ]

    def refs(self, origins: Iterable[str] | None = None) -> list[FunctionRef]:
        """Return the references of the given origins (see :meth:`items`)."""
        return [ref for ref, _ in self.items(origins)]

    def find(self, key: CostFunctionKey) -> list[FunctionRef]:
        """Return a reference for every origin that holds ``key``, in origin order."""
        return [
            FunctionRef(name, key)
            for name, registry in self._registries.items()
            if key in registry
        ]

    def compare(self, first: str, second: str) -> OriginComparison:
        """Compare the functions of two origins key by key.

        Functions with the same key are equal if all their fields are equal
        (dataclass equality).

        :param first: Name of the first origin.
        :param second: Name of the second origin.
        :return: The keys grouped; each group in the registry order of the
            origin it is taken from (shared keys in that of ``first``).
        :raises KeyError: If an origin is unknown.
        """
        a = self._registries[first]
        b = self._registries[second]
        equal: list[CostFunctionKey] = []
        different: list[CostFunctionKey] = []
        only_first: list[CostFunctionKey] = []
        for function in a:
            other = b.get(function.key)
            if other is None:
                only_first.append(function.key)
            elif other == function:
                equal.append(function.key)
            else:
                different.append(function.key)
        only_second = [function.key for function in b if function.key not in a]
        return OriginComparison(
            first=first,
            second=second,
            equal=tuple(equal),
            different=tuple(different),
            only_first=tuple(only_first),
            only_second=tuple(only_second),
            first_label=self._infos[first].label,
            second_label=self._infos[second].label,
        )

    # ------------------------------------------------------------------
    # Container protocol
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return sum(len(registry) for registry in self._registries.values())

    def __contains__(self, ref: object) -> bool:
        return isinstance(ref, FunctionRef) and self.get(ref) is not None
