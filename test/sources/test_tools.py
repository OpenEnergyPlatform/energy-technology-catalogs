"""Tests of the maintainer scripts in ``tools/``.

The scripts are not part of the package; they are loaded from their files.
All rows and values are synthetic.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

import importlib.util
import math
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest


TOOLS = Path(__file__).resolve().parents[2] / "tools"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


correct = _load("correct_oep_values")

BASE = "https://example.org/api/v0"


def _rows(wert="12 345 678 901", uid="u1"):
    return [
        {"id": 1, "uid": uid, "wert": wert},
        {"id": 2, "uid": "u2", "wert": "7,5"},
    ]


def _corrections(*entries):
    columns = ["id", "uid", "column", "old", "new"]
    return pd.DataFrame(list(entries), columns=columns, dtype=str)


FIX = ("1", "u1", "wert", "12 345 678 901", "1234,5678901")


def _action(rows, *entries):
    plan = correct.plan_corrections(rows, _corrections(*entries))
    return plan["action"].tolist()


def _ok(rowcount=1):
    response = Mock()
    response.ok = True
    response.status_code = 200
    response.json.return_value = {"rowcount": rowcount}
    return response


def _write_plan(*ids):
    rows = [
        {"id": i, "uid": f"u{n}", "column": "wert", "old": "1", "new": f"{n},5"}
        for n, i in enumerate(ids, start=1)
    ]
    plan = pd.DataFrame(rows)
    plan["live"] = plan["old"]
    plan["action"] = "write"
    return plan


# ----------------------------------------------------------------------
# plan_corrections
# ----------------------------------------------------------------------


def test_plans_write_for_matching_row():
    plan = correct.plan_corrections(_rows(), _corrections(FIX))
    assert list(plan.columns) == ["id", "uid", "column", "old", "new", "live", "action"]
    assert plan["action"].tolist() == ["write"]
    assert plan["live"].tolist() == ["12 345 678 901"]


def test_reports_already_corrected():
    assert _action(_rows(wert="1234,5678901"), FIX) == ["done"]


def test_skips_row_when_live_value_differs():
    assert _action(_rows(wert="999"), FIX) == ["conflict"]


def test_comparison_is_exact_text():
    assert _action(_rows(wert=" 12 345 678 901"), FIX) == ["conflict"]
    assert _action(_rows(wert=None), FIX) == ["conflict"]


def test_uid_mismatch_is_conflict():
    assert _action(_rows(uid="other"), FIX) == ["conflict"]


def test_missing_id_is_reported():
    assert _action(_rows(), ("99", "u99", "wert", "1", "2")) == ["missing"]


def test_missing_correction_column_raises():
    with pytest.raises(ValueError, match="new"):
        correct.plan_corrections(_rows(), _corrections(FIX).drop(columns="new"))


# ----------------------------------------------------------------------
# apply_corrections
# ----------------------------------------------------------------------


def test_apply_writes_only_write_rows():
    plan = pd.concat([_write_plan(3, 4), _write_plan(5).assign(action="done")])
    session = Mock()
    session.post.return_value = _ok()
    assert correct.apply_corrections(plan, "t", "t", session, base_url=BASE) == 2
    assert session.post.call_count == 2
    for call, (row_id, new) in zip(
        session.post.call_args_list, [(3, "1,5"), (4, "2,5")], strict=True
    ):
        assert call.args[0] == f"{BASE}/tables/t/rows/{row_id}"
        assert call.kwargs["headers"] == {"Authorization": "Token t"}
        assert call.kwargs["json"] == {"query": {"wert": new}}


def test_apply_raises_on_failed_response():
    session = Mock()
    failed = Mock(ok=False, status_code=403, text="forbidden")
    session.post.return_value = failed
    with pytest.raises(RuntimeError, match="u1"):
        correct.apply_corrections(_write_plan(3, 4), "t", "t", session, base_url=BASE)
    assert session.post.call_count == 1


@pytest.mark.parametrize("row_id", [0, -3, None, math.nan, "", "abc", "1.5", 2.5])
def test_apply_rejects_invalid_id(row_id):
    plan = _write_plan(3, 4).astype({"id": object})
    plan.loc[1, "id"] = row_id
    session = Mock()
    with pytest.raises(ValueError, match="id"):
        correct.apply_corrections(plan, "t", "t", session, base_url=BASE)
    session.post.assert_not_called()


@pytest.mark.parametrize("body", [{"rowcount": 0}, {"rowcount": 2}, {}, ["x"]])
def test_apply_fails_on_rowcount_not_one(body):
    session = Mock()
    session.post.return_value = _ok()
    session.post.return_value.json.return_value = body
    with pytest.raises(RuntimeError, match="u1"):
        correct.apply_corrections(_write_plan(3, 4), "t", "t", session, base_url=BASE)
    assert session.post.call_count == 1


# ----------------------------------------------------------------------
# main
# ----------------------------------------------------------------------


@pytest.fixture
def corrections_csv(tmp_path):
    path = tmp_path / "corrections.csv"
    _corrections(FIX).to_csv(path, sep=";", index=False, encoding="utf-8")
    return path


@pytest.fixture
def client(monkeypatch):
    fake = Mock()
    fake.rows.side_effect = [_rows(), _rows(wert="1234,5678901")]
    fake.session.post.return_value = _ok()
    monkeypatch.setattr(correct, "OEPClient", Mock(return_value=fake))
    return fake


def test_dry_run_does_not_need_token(monkeypatch, capsys, client, corrections_csv):
    monkeypatch.delenv("OEP_API_TOKEN", raising=False)
    assert correct.main(["t", str(corrections_csv)]) == 0
    client.session.post.assert_not_called()
    out = capsys.readouterr().out
    assert "write" in out
    assert "u1" in out


def test_apply_without_token_exits(monkeypatch, client, corrections_csv):
    monkeypatch.delenv("OEP_API_TOKEN", raising=False)
    with pytest.raises(SystemExit):
        correct.main(["t", str(corrections_csv), "--apply"])
    client.session.post.assert_not_called()


def test_apply_refuses_conflicts(monkeypatch, client, corrections_csv):
    monkeypatch.setenv("OEP_API_TOKEN", "secret")
    client.rows.side_effect = [_rows(wert="999")]
    with pytest.raises(SystemExit):
        correct.main(["t", str(corrections_csv), "--apply"])
    client.session.post.assert_not_called()


def test_apply_writes_and_verifies(monkeypatch, capsys, client, corrections_csv):
    monkeypatch.setenv("OEP_API_TOKEN", "secret")
    assert correct.main(["t", str(corrections_csv), "--apply"]) == 0
    assert client.session.post.call_count == 1
    assert client.rows.call_count == 2
    assert "secret" not in capsys.readouterr().out


def test_apply_reports_failed_verification(monkeypatch, client, corrections_csv):
    monkeypatch.setenv("OEP_API_TOKEN", "secret")
    client.rows.side_effect = [_rows(), _rows()]
    assert correct.main(["t", str(corrections_csv), "--apply"]) == 1


# ----------------------------------------------------------------------
# update_kww_snapshot
# ----------------------------------------------------------------------


snapshot = _load("update_kww_snapshot")


def _snapshot_rows(*ids):
    columns = ["id", "uid", "parameter", "wert", "einheit"]
    rows = {
        "3": ["3", "u3", "     davon Installationskosten", "3,25", "%"],
        "1": ["1", "u1", "Parameter a", "1500", None],
        "2": ["2", "u2", "Lebensdauer", None, "a; Jahre"],
        "10": ["10", "u10", "Parameter b", "0,8", None],
        "x": ["x", "ux", "Parameter b", "-", None],
    }
    return pd.DataFrame([rows[i] for i in ids], columns=columns, dtype=object)


def test_write_snapshot_round_trips_text(tmp_path):
    from energy_technology_catalogs.sources.kww_technikkatalog import (
        KWWTechnikkatalogAdapter,
    )

    path = tmp_path / "snapshot.csv"
    snapshot.write_snapshot(_snapshot_rows("10", "x", "3", "1", "2"), path)
    content = path.read_bytes()
    assert content.startswith(b"\xef\xbb\xbf")
    assert b"\r\n" not in content
    read = KWWTechnikkatalogAdapter(snapshot_path=path).read_snapshot()
    pd.testing.assert_frame_equal(read, _snapshot_rows("1", "2", "3", "10", "x"))


def test_diff_summary_counts_changes():
    old = _snapshot_rows("1", "2", "3")
    new = _snapshot_rows("2", "3", "10")
    new.loc[new["id"] == "3", "wert"] = "3,5"
    summary = snapshot.diff_summary(old, new)
    assert "1 added, 1 removed, 1 changed" in summary
    assert "added: u10" in summary
    assert "removed: u1" in summary
    assert "changed: u3" in summary


def test_diff_summary_of_equal_rows():
    rows = _snapshot_rows("1", "2")
    assert snapshot.diff_summary(rows, rows.iloc[::-1]).startswith(
        "0 added, 0 removed, 0 changed"
    )


def test_main_writes_snapshot(monkeypatch, capsys, tmp_path):
    from energy_technology_catalogs.sources.base import ConversionIssue

    rows = _snapshot_rows("3", "1").assign(technologie="X_zentral")
    adapter = Mock()
    adapter.snapshot_path = tmp_path / "default.csv"
    adapter.fetch.return_value = rows
    adapter.select_rows.return_value = rows
    issues = [
        ConversionIssue("X", "size", "u1", "label used", "info"),
        ConversionIssue("X", "parameter_a", "u1", "check this", "warning"),
    ]
    adapter.to_cost_functions.return_value = Mock(functions=[1, 2], issues=issues)
    monkeypatch.setattr(
        snapshot, "KWWTechnikkatalogAdapter", Mock(return_value=adapter)
    )
    path = tmp_path / "out.csv"
    assert snapshot.main(["--output", str(path)]) == 0
    adapter.fetch.assert_called_once_with("oep")
    assert path.is_file()
    out = capsys.readouterr().out
    assert "2 added" in out
    assert "2 cost function(s), 0 error, 1 warning, 1 info" in out
    assert "check this" in out
    assert "label used" not in out
    assert snapshot.main([]) == 0
    assert adapter.snapshot_path.is_file()
    capsys.readouterr()
    assert snapshot.main([]) == 0
    assert "0 added, 0 removed, 0 changed" in capsys.readouterr().out
