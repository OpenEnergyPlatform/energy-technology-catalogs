"""Write corrected values into a table on the Open Energy Platform (OEP).

Maintainer script, not part of the package. It reads a corrections file,
downloads the table, and plans one action per correction by comparing the
live value of the named column with ``old`` and ``new`` as exact text:

- ``write``: live value equals ``old``, the row will be updated,
- ``done``: live value already equals ``new``,
- ``conflict``: the ``uid`` differs or the live value is neither ``old``
  nor ``new`` (someone else changed the row), nothing is written,
- ``missing``: no row with this ``id``.

Without ``--apply`` the script only prints the plan (dry run, no token
needed). With ``--apply`` it reads the API token from the environment
variable ``OEP_API_TOKEN``, refuses to run if any correction is a
``conflict`` or ``missing``, updates the ``write`` rows one by one with
``POST <api>/tables/<table>/rows/<id>`` and finally downloads the table
again to check that every written row holds its ``new`` value. The token is
never printed.

Corrections file: ``;``-separated, UTF-8, columns ``id;uid;column;old;new``,
all read as text.

Usage::

    python tools/correct_oep_values.py <table> <corrections.csv>            # dry run
    python tools/correct_oep_values.py <table> <corrections.csv> --apply    # write

Exit code 0 on success (dry run, or all written rows verified), 1 if the
verification after writing fails.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from energy_technology_catalogs.sources.oep import OEP_API_URL, OEPClient


CORRECTION_COLUMNS = ("id", "uid", "column", "old", "new")
"""Columns of the corrections file."""

PLAN_COLUMNS = (*CORRECTION_COLUMNS, "live", "action")
"""Columns of the plan returned by :func:`plan_corrections`."""

TOKEN_VARIABLE = "OEP_API_TOKEN"
"""Environment variable holding the OEP API token."""

_TIMEOUT_S = 30.0
"""Timeout of one update request in s."""

_BODY_EXCERPT_CHARS = 200
"""Number of characters of a response body quoted in error messages."""


def read_corrections(path: Path) -> pd.DataFrame:
    """Read a corrections file, all values as text.

    :param path: Path of the ``;``-separated UTF-8 file.
    :return: Corrections with the columns of :data:`CORRECTION_COLUMNS`.
    """
    return pd.read_csv(
        path, sep=";", dtype=str, keep_default_na=False, encoding="utf-8"
    )


def plan_corrections(
    rows: list[dict[str, Any]], corrections: pd.DataFrame
) -> pd.DataFrame:
    """Decide for each correction whether it can be written.

    Values are compared as exact text (no stripping, no number parsing); a
    live value that is not a string (e.g. ``None``) never matches.

    :param rows: Live rows of the table as returned by ``OEPClient.rows``.
    :param corrections: Corrections with the columns of
        :data:`CORRECTION_COLUMNS` as text.
    :return: One row per correction with the columns of
        :data:`PLAN_COLUMNS`; ``live`` is the current value of ``column``
        (``None`` for a missing row), ``action`` one of ``"write"``,
        ``"done"``, ``"conflict"``, ``"missing"``.
    :raises ValueError: If a column of :data:`CORRECTION_COLUMNS` is missing.
    """
    absent = [c for c in CORRECTION_COLUMNS if c not in corrections.columns]
    if absent:
        raise ValueError(f"corrections lack the column(s) {', '.join(absent)}")
    by_id = {str(row.get("id")): row for row in rows}
    records = []
    for correction in corrections.to_dict("records"):
        row = by_id.get(str(correction["id"]))
        live: Any = None
        if row is None:
            action = "missing"
        else:
            live = row.get(correction["column"])
            live_uid = row.get("uid")
            if live_uid is None or str(live_uid) != correction["uid"]:
                action = "conflict"
            elif isinstance(live, str) and live == correction["new"]:
                action = "done"
            elif isinstance(live, str) and live == correction["old"]:
                action = "write"
            else:
                action = "conflict"
        record = {c: correction[c] for c in CORRECTION_COLUMNS}
        records.append({**record, "live": live, "action": action})
    return pd.DataFrame(records, columns=list(PLAN_COLUMNS))


def _row_id(value: Any, uid: Any) -> int:
    """Return a row id that is safe to put into an update URL.

    An update without an id would change every row of the table, so only a
    positive integer (or its decimal text) is accepted.

    :param value: The ``id`` of a plan row.
    :param uid: The ``uid`` of the plan row, for the error message.
    :return: The id as positive int.
    :raises ValueError: If the value is not a positive integer.
    """
    number: int | None = None
    if isinstance(value, bool):
        number = None
    elif isinstance(value, int):
        number = value
    elif isinstance(value, float):
        if math.isfinite(value) and value.is_integer():
            number = int(value)
    elif isinstance(value, str) and re.fullmatch("[0-9]+", value):
        number = int(value)
    else:
        try:  # numpy integers
            if int(value) == value:
                number = int(value)
        except (TypeError, ValueError):
            number = None
    if number is None or number <= 0:
        raise ValueError(f"invalid row id {value!r} for uid {uid!r}")
    return number


def apply_corrections(
    plan: pd.DataFrame,
    table: str,
    token: str,
    session: requests.Session,
    base_url: str = OEP_API_URL,
) -> int:
    """Write the ``write`` rows of a plan to the OEP, one request per row.

    All ids are checked before the first request. Each row is updated with
    ``POST {base_url}/tables/{table}/rows/{id}`` and the body
    ``{"query": {column: new}}``; the answer must be a success status with
    ``{"rowcount": 1}``. The first failure stops the run.

    :param plan: Plan from :func:`plan_corrections`.
    :param table: Name of the OEP table.
    :param token: OEP API token (sent as ``Authorization: Token <token>``).
    :param session: HTTP session used for the requests.
    :param base_url: Base URL of the OEP API, without trailing slash.
    :return: Number of rows written.
    :raises ValueError: If a ``write`` row has no positive integer id; no
        request is sent then.
    :raises RuntimeError: If an update fails or does not change exactly one
        row; the message names the ``uid`` and the rows written before.
    """
    records = plan[plan["action"] == "write"].to_dict("records")
    ids = [_row_id(r["id"], r["uid"]) for r in records]
    headers = {"Authorization": f"Token {token}"}
    url_base = base_url.rstrip("/")
    written = 0
    for row_id, record in zip(ids, records, strict=True):
        url = f"{url_base}/tables/{table}/rows/{row_id}"
        response = session.post(
            url,
            headers=headers,
            json={"query": {record["column"]: record["new"]}},
            timeout=_TIMEOUT_S,
        )
        failure = _update_failure(response)
        if failure:
            raise RuntimeError(
                f"update of uid {record['uid']!r} (id {row_id}) failed: "
                f"{failure}; {written} row(s) written before"
            )
        written += 1
    return written


def _update_failure(response: requests.Response) -> str:
    """Describe why an update response is not a success.

    :param response: Response of one update request.
    :return: Empty string on success (status ok and ``rowcount`` exactly
        1), otherwise a short description.
    """
    if not response.ok:
        excerpt = response.text[:_BODY_EXCERPT_CHARS]
        return f"status {response.status_code}: {excerpt!r}"
    try:
        body = response.json()
    except ValueError:
        return "body is not JSON"
    rowcount = body.get("rowcount") if isinstance(body, dict) else None
    if type(rowcount) is not int or rowcount != 1:
        return f"expected rowcount 1, got {body!r}"
    return ""


def main(argv: list[str] | None = None) -> int:
    """Run the script.

    :param argv: Command line arguments without the program name;
        ``sys.argv[1:]`` if ``None``.
    :return: Exit code: 0 on success, 1 if the verification failed.
    :raises SystemExit: With ``--apply`` if the token is not set or a
        correction is a conflict or missing.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("table", help="name of the OEP table")
    parser.add_argument("corrections", type=Path, help="corrections file")
    parser.add_argument("--apply", action="store_true", help="write the corrections")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        # damaged table values may hold characters the console cannot encode
        sys.stdout.reconfigure(errors="backslashreplace")

    corrections = read_corrections(args.corrections)
    token = ""
    if args.apply:
        token = os.environ.get(TOKEN_VARIABLE, "")
        if not token:
            raise SystemExit(f"--apply needs the environment variable {TOKEN_VARIABLE}")

    client = OEPClient()
    plan = plan_corrections(client.rows(args.table), corrections)
    print(plan["action"].value_counts().to_string())
    print(plan.to_string(index=False))
    if not args.apply:
        print("Dry run: nothing written.")
        return 0

    blocked = plan["action"].isin(["conflict", "missing"]).sum()
    if blocked:
        raise SystemExit(
            f"Refusing to write: {blocked} correction(s) are conflict or missing."
        )
    written = apply_corrections(
        plan, args.table, token, client.session, base_url=client.base_url
    )
    print(f"Written: {written} row(s).")

    written_plan = plan[plan["action"] == "write"]
    check = plan_corrections(client.rows(args.table), written_plan)
    failed = check[check["action"] != "done"]
    if not failed.empty:
        print("Verification failed for:")
        print(failed.to_string(index=False))
        return 1
    print(f"Verified: {len(check)} row(s) hold their new value.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
