"""Thin read-only client for the REST API of the Open Energy Platform (OEP).

Each call sends one GET request (no pagination): ``rows`` returns all rows
of a table as a list of dicts, ``metadata`` the table's metadata document.
Connection errors, timeouts and server errors (5xx) are retried without a
pause up to ``retries`` times and then raised as :class:`OEPUnavailable`,
as are other client errors and bodies that are not the expected JSON. A
missing table (404) raises :class:`LookupError` at once.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import logging
from typing import Any

import requests


logger = logging.getLogger(__name__)

OEP_API_URL = "https://openenergyplatform.org/api/v0"
"""Base URL of the OEP REST API."""

_BODY_EXCERPT_CHARS = 200
"""Number of characters of a response body quoted in error messages."""


class OEPUnavailable(RuntimeError):
    """The OEP could not be reached or did not answer as expected."""


class OEPClient:
    """Read tables and metadata from the OEP REST API.

    :param base_url: Base URL of the API, without trailing slash.
    :param timeout_s: Timeout of one request in s.
    :param retries: Number of repetitions after a failed attempt
        (connection error, timeout, 5xx); ``retries + 1`` attempts in total.
    :param session: HTTP session to use; a new :class:`requests.Session`
        if ``None``.
    """

    def __init__(
        self,
        base_url: str = OEP_API_URL,
        timeout_s: float = 30.0,
        retries: int = 2,
        session: requests.Session | None = None,
    ) -> None:
        if retries < 0:
            raise ValueError(f"retries must not be negative, got {retries}")
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.retries = retries
        self.session = session if session is not None else requests.Session()

    def rows(self, table: str) -> list[dict[str, Any]]:
        """Return all rows of a table.

        :param table: Name of the OEP table.
        :return: Rows as dicts of column name to value, as delivered.
        :raises LookupError: If the table does not exist (404).
        :raises OEPUnavailable: If the OEP cannot be reached, answers with an
            error, or the body is not a JSON list.
        """
        body = self._get_json(table, f"{self.base_url}/tables/{table}/rows/")
        if not isinstance(body, list):
            raise OEPUnavailable(
                f"rows of table {table!r}: expected a JSON list, "
                f"got {type(body).__name__}"
            )
        return body

    def metadata(self, table: str) -> dict[str, Any]:
        """Return the metadata document of a table.

        :param table: Name of the OEP table.
        :return: Metadata as delivered (OEP metadata JSON).
        :raises LookupError: If the table does not exist (404).
        :raises OEPUnavailable: If the OEP cannot be reached, answers with an
            error, or the body is not a JSON object.
        """
        body = self._get_json(table, f"{self.base_url}/tables/{table}/meta/")
        if not isinstance(body, dict):
            raise OEPUnavailable(
                f"metadata of table {table!r}: expected a JSON object, "
                f"got {type(body).__name__}"
            )
        return body

    def _get_json(self, table: str, url: str) -> Any:
        """Send one GET with retries and return the decoded JSON body.

        :param table: Name of the table, for error messages.
        :param url: Full request URL.
        :return: Decoded JSON body.
        :raises LookupError: On status 404.
        :raises OEPUnavailable: After the last failed attempt, on another
            client error or on a body that is not JSON.
        """
        failure = ""
        for attempt in range(1, self.retries + 2):
            try:
                response = self.session.get(url, timeout=self.timeout_s)
            except (requests.ConnectionError, requests.Timeout) as error:
                failure = f"{type(error).__name__}: {error}"
            else:
                status = response.status_code
                if status < 400:
                    try:
                        return response.json()
                    except ValueError as error:
                        raise OEPUnavailable(
                            f"GET {url}: body is not JSON: "
                            f"{response.text[:_BODY_EXCERPT_CHARS]!r}"
                        ) from error
                if status == 404:
                    raise LookupError(f"OEP table {table!r} not found ({url})")
                failure = f"status {status}: {response.text[:_BODY_EXCERPT_CHARS]!r}"
                if status < 500:
                    raise OEPUnavailable(f"GET {url}: {failure}")
            logger.debug("GET %s attempt %d failed: %s", url, attempt, failure)
        raise OEPUnavailable(
            f"GET {url} failed after {self.retries + 1} attempts: {failure}"
        )
