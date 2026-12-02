"""Tests of size unit normalisation.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

import pytest

from energy_technology_catalogs.sources.units import UnknownUnit, normalize_size_unit


@pytest.mark.parametrize(
    ("unit", "expected"),
    [
        ("kWth", ("kW", 1.0)),
        ("MWth", ("kW", 1e3)),
        ("MWel", ("kW", 1e3)),
        ("m³", ("m3", 1.0)),
        ("m2", ("m2", 1.0)),
        (" l/min ", ("l/min", 1.0)),
    ],
)
def test_normalize_size_unit(unit, expected):
    assert normalize_size_unit(unit) == expected


@pytest.mark.parametrize("unit", ["GWth", "kwth", "m\ufffd"])
def test_unknown_unit_raises(unit):
    with pytest.raises(UnknownUnit):
        normalize_size_unit(unit)
