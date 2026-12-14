"""Synthetic catalog rows and files for the tests of the data sources.

All numbers are synthetic; they only mimic the format of the catalog table
(long format, German number text, one support point per ``dimensionierung``).

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import pandas as pd
import pytest

from energy_technology_catalogs.sources.kww_technikkatalog import RAW_COLUMNS


TECHNOLOGIE = "Kessel_dezentral"
TECHNOLOGY = "Kessel (dezentral)"
DEFAULT_MAPPING = ((TECHNOLOGIE, TECHNOLOGY, "GAS_BOILER", "True", ""),)


def pytest_configure(config):
    """Register the marker of tests that need the network."""
    config.addinivalue_line(
        "markers", "network: needs the Open Energy Platform (set ETC_NETWORK_TESTS=1)"
    )


def german(value: float) -> str:
    """Write a number with decimal comma and without grouping."""
    text = f"{value:.9f}".rstrip("0").rstrip(".")
    return text.replace(".", ",")


def make_raw_rows(
    technologie: str = TECHNOLOGIE,
    unit: str = "kWth",
    sizes: tuple[float, ...] = (10, 20, 50, 100),
    a: float = 1500.0,
    b: float = 0.8,
    years: tuple[int, ...] = (2026, 2030),
    share_percent: tuple[float, ...] = (30, 30, 30, 30),
    om_factor: float = 0.02,
    lifetime: float = 20,
    uncertainty: str | None = "0,2",
    labels: tuple[str, ...] | None = None,
    size_rows: bool = True,
    size_factor: float = 1.0,
    first_id: int = 1,
) -> pd.DataFrame:
    """Build raw catalog rows of one technology as text.

    Parameter ``a`` of year ``i`` (index in ``years``) is ``a * 0.9**i``; the
    support points (year 2026) have the total ``a * (size * size_factor)**b``
    in EUR, the O&M cost ``om_factor * total`` in EUR/a and the given shares.

    :param labels: Texts of ``dimensionierung``; default: the sizes.
    :param size_rows: Whether each support point has a size row.
    :param size_factor: Factor from ``unit`` to the unit of ``a``/``b``.
    :param first_id: ``id`` of the first row.
    """
    labels = labels or tuple(german(size) for size in sizes)
    rows: list[dict[str, str | None]] = []

    def add(parameter, jahr, wert, einheit=None, label=None, **extra):
        number = first_id + len(rows)
        rows.append(
            {
                "id": str(number),
                "uid": f"{technologie}-{number}",
                "technologie": technologie,
                "dimensionierung": label,
                "dimensionierungseinheit": unit if label is not None else None,
                "parameter": parameter,
                "jahr": str(jahr),
                "wert": wert,
                "einheit": einheit,
                "unsicherheit": extra.get("unsicherheit"),
                "quellen": "synthetic",
                "anmerkungen": None,
            }
        )

    for index, year in enumerate(years):
        add("Parameter a", year, german(a * 0.9**index))
        add("Parameter b", year, german(b))
    for size, share, label in zip(sizes, share_percent, labels):
        total = a * (size * size_factor) ** b
        if size_rows:
            add("Thermische Leistung", 2026, german(size), unit, label)
        add(
            "Investitionskosten gesamt",
            2026,
            german(total),
            "€",
            label,
            unsicherheit=uncertainty,
        )
        add("     davon Installationskosten", 2026, german(share), "%", label)
        add("Jährliche Fixkosten O&M", 2026, german(om_factor * total), "€/a", label)
        add("Lebensdauer", 2026, german(lifetime), "a", label)
        add("Wirkungsgrad", 2026, "95", "%", label)
    return pd.DataFrame(rows, columns=list(RAW_COLUMNS), dtype=object)


def write_mapping(path, rows=DEFAULT_MAPPING):
    """Write a mapping file with comment lines and the given rows."""
    lines = [
        "# comment line",
        "technologie;technology;technology_type;include;note",
        *(";".join(row) for row in rows),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_snapshot_file(path, frame):
    """Write rows in the snapshot format (``;``, UTF-8 with BOM)."""
    frame.to_csv(path, sep=";", index=False, encoding="utf-8-sig")
    return path


@pytest.fixture
def raw_rows():
    """Factory of synthetic raw rows, see :func:`make_raw_rows`."""
    return make_raw_rows


@pytest.fixture
def mapping_file(tmp_path):
    """Factory writing a mapping file into ``tmp_path``."""

    def write(rows=DEFAULT_MAPPING, name="mapping.csv"):
        return write_mapping(tmp_path / name, rows)

    return write


@pytest.fixture
def snapshot_file(tmp_path):
    """Factory writing a snapshot file into ``tmp_path``."""

    def write(frame, name="snapshot.csv"):
        return write_snapshot_file(tmp_path / name, frame)

    return write
