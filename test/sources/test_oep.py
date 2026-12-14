"""Tests of the OEP client with a mocked HTTP session.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

from unittest.mock import Mock

import pytest
import requests

from energy_technology_catalogs.sources.oep import (
    OEP_API_URL,
    OEPClient,
    OEPUnavailable,
)


ROWS = [{"id": 1, "wert": "3,25"}, {"id": 2, "wert": "42"}]  # synthetic


def _response(status_code=200, body=None, text=""):
    response = Mock()
    response.status_code = status_code
    response.json.return_value = body
    response.text = text
    return response


def _client(*responses, retries=2):
    session = Mock()
    session.get.side_effect = list(responses)
    return OEPClient(session=session, retries=retries), session


def test_rows_calls_table_url():
    client, session = _client(_response(body=ROWS))
    assert client.rows("t") == ROWS
    session.get.assert_called_once_with(f"{OEP_API_URL}/tables/t/rows/", timeout=30.0)


def test_metadata_calls_meta_url():
    meta = {"name": "t", "resources": []}
    client, session = _client(_response(body=meta))
    assert client.metadata("t") == meta
    session.get.assert_called_once_with(f"{OEP_API_URL}/tables/t/meta/", timeout=30.0)


def test_retries_on_connection_error():
    client, session = _client(requests.ConnectionError("down"), _response(body=ROWS))
    assert client.rows("t") == ROWS
    assert session.get.call_count == 2


def test_gives_up_after_retries():
    client, session = _client(*[requests.ConnectionError("down")] * 3)
    with pytest.raises(OEPUnavailable):
        client.rows("t")
    assert session.get.call_count == 3


def test_timeout_is_unavailable():
    client, _ = _client(*[requests.Timeout("slow")] * 3)
    with pytest.raises(OEPUnavailable):
        client.rows("t")


def test_5xx_is_unavailable():
    client, session = _client(*[_response(status_code=503, text="busy")] * 3)
    with pytest.raises(OEPUnavailable, match="503"):
        client.rows("t")
    assert session.get.call_count == 3


def test_404_raises_lookup_error():
    client, session = _client(_response(status_code=404, text="not found"))
    with pytest.raises(LookupError, match="no_such_table"):
        client.rows("no_such_table")
    assert session.get.call_count == 1


def test_non_json_body_is_unavailable():
    response = _response(text="<html>error</html>")
    response.json.side_effect = ValueError("no JSON")
    client, _ = _client(response)
    with pytest.raises(OEPUnavailable):
        client.rows("t")


def test_rows_must_be_a_list():
    client, _ = _client(_response(body={"reason": "x"}))
    with pytest.raises(OEPUnavailable):
        client.rows("t")
