"""Normalisation of size units.

Catalog tables give the size of a technology in units such as ``kWth``,
``MWth``, ``m³`` or ``l/min``. :func:`normalize_size_unit` maps each to a
normalised unit and a factor ``k`` with ``size_norm = size_cat * k``; the
thermal/electric suffix is dropped (``kWth`` and ``kWel`` both become
``kW``), since the technology itself states which power is meant.

Only sizes are scaled, never the parameters of a cost curve: the catalog
gives its cost curve parameters ``a`` and ``b`` (absolute cost
``C = a * P**b``) for the size ``P`` in the normalised unit, i.e. in kW even
where its support points list the size in MWth. A unit that is not in the
table (including one with damaged characters such as U+FFFD) is refused with
:class:`UnknownUnit` instead of guessed.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

from __future__ import annotations


_SIZE_UNITS: dict[str, tuple[str, float]] = {
    "kWth": ("kW", 1.0),
    "MWth": ("kW", 1e3),
    "kWel": ("kW", 1.0),
    "MWel": ("kW", 1e3),
    "l": ("l", 1.0),
    "m³": ("m3", 1.0),
    "m3": ("m3", 1.0),
    "m²": ("m2", 1.0),
    "m2": ("m2", 1.0),
    "l/min": ("l/min", 1.0),
}
"""Catalog size unit -> (normalised unit, factor to the normalised unit)."""


class UnknownUnit(ValueError):
    """A size unit that is not in the unit table."""


def normalize_size_unit(unit: str) -> tuple[str, float]:
    """Normalise a catalog size unit.

    Matching is exact (case-sensitive) on the stripped text.

    :param unit: Size unit of the catalog, e.g. ``"MWth"`` or ``" m³ "``.
    :return: Normalised unit and factor ``k`` with
        ``size_norm = size_cat * k``, e.g. ``("kW", 1000.0)`` for ``MWth``.
    :raises UnknownUnit: If the unit is not in the unit table.
    """
    try:
        return _SIZE_UNITS[unit.strip()]
    except KeyError:
        raise UnknownUnit(f"unknown size unit: {unit!r}") from None
