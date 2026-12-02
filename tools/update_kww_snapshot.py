"""Refresh the snapshot of the KWW-Technikkatalog in the package.

Maintainer script, not part of the package. It downloads the table
``kww_technikkatalog_waermeplanung`` from the Open Energy Platform (OEP),
keeps the rows the adapter reads (mapped, included technologies; the
parameters of ``ADAPTER_PARAMETERS``), prints what changed against the
existing snapshot (added, removed and changed ``uid``), writes the snapshot
and prints a summary of the conversion into cost functions.

The snapshot is an unchanged copy of the selected rows: all columns, values
as delivered, sorted by ``id``; ``;``-separated, UTF-8 with BOM, ``\\n`` line
ends, an empty cell for a missing value.

Usage::

    python tools/update_kww_snapshot.py                      # default path
    python tools/update_kww_snapshot.py --output <file.csv>  # other path

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from energy_technology_catalogs.sources.kww_technikkatalog import (
    KWWTechnikkatalogAdapter,
    read_snapshot_file,
)


def write_snapshot(rows: pd.DataFrame, path: Path) -> None:
    """Write rows as snapshot, sorted by ``id``, values unchanged.

    :param rows: Raw rows as text or ``None``.
    :param path: Path of the snapshot file (overwritten).
    """
    order = pd.to_numeric(rows["id"], errors="coerce").to_numpy(dtype=float)
    ordered = rows.iloc[np.argsort(np.nan_to_num(order, nan=np.inf), kind="stable")]
    ordered.to_csv(
        path, sep=";", index=False, encoding="utf-8-sig", lineterminator="\n"
    )


def _by_uid(rows: pd.DataFrame, columns: list[str]) -> dict[Any, tuple[Any, ...]]:
    """Row values over ``columns`` (``None`` where absent) by ``uid``."""
    values = [
        rows[column] if column in rows.columns else [None] * len(rows)
        for column in columns
    ]
    return {
        uid: tuple(None if pd.isna(value) else value for value in row)
        for uid, row in zip(rows["uid"], zip(*values))
    }


def diff_summary(old: pd.DataFrame, new: pd.DataFrame) -> str:
    """Describe the changes between two versions of the snapshot rows.

    Rows are matched by ``uid``; a row counts as changed if any value of
    any column differs.

    :param old: Rows of the existing snapshot.
    :param new: Rows to be written.
    :return: First line ``"<n> added, <n> removed, <n> changed row(s)"``,
        then one line per non-empty group listing the ``uid`` values.
    """
    columns = list(dict.fromkeys([*old.columns, *new.columns]))
    before = _by_uid(old, columns)
    after = _by_uid(new, columns)
    groups = {
        "added": sorted(set(after) - set(before), key=str),
        "removed": sorted(set(before) - set(after), key=str),
        "changed": sorted(
            (uid for uid in set(after) & set(before) if after[uid] != before[uid]),
            key=str,
        ),
    }
    lines = [", ".join(f"{len(uids)} {name}" for name, uids in groups.items())]
    lines[0] += " row(s)"
    lines += [
        f"{name}: {', '.join(map(str, uids))}" for name, uids in groups.items() if uids
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Run the script.

    :param argv: Command line arguments without the program name;
        ``sys.argv[1:]`` if ``None``.
    :return: Exit code 0.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--output", type=Path, default=None, help="snapshot file (default: package)"
    )
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        # table values may hold characters the console cannot encode
        sys.stdout.reconfigure(errors="backslashreplace")

    adapter = KWWTechnikkatalogAdapter()
    path = args.output if args.output is not None else adapter.snapshot_path
    rows = adapter.select_rows(adapter.fetch("oep"))
    old = read_snapshot_file(path) if path.is_file() else rows.iloc[0:0]
    print(diff_summary(old, rows))
    write_snapshot(rows, path)
    print(
        f"Wrote {len(rows)} row(s) of {rows['technologie'].nunique()} "
        f"technologie value(s) to {path}"
    )

    result = adapter.to_cost_functions(rows)
    counts = {
        severity: sum(issue.severity == severity for issue in result.issues)
        for severity in ("error", "warning", "info")
    }
    print(
        f"Conversion: {len(result.functions)} cost function(s), "
        + ", ".join(f"{n} {severity}" for severity, n in counts.items())
    )
    for issue in result.issues:
        if issue.severity != "info":
            print(
                f"  {issue.severity}: {issue.technology} [{issue.parameter}] "
                f"{issue.uid} {issue.message}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
