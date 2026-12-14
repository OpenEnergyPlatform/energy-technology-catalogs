"""Tests of the KWW-Technikkatalog adapter.

All rows are synthetic (see ``conftest.py``).

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

import logging
from unittest.mock import Mock

import pandas as pd
import pytest

from energy_technology_catalogs.costs import (
    CostBasis,
    CostFunctionKey,
    PowerLaw,
    TechnologyType,
)
from energy_technology_catalogs.costs.forms import Constant, PiecewiseLinear
from energy_technology_catalogs.sources import kww_technikkatalog as kww
from energy_technology_catalogs.sources.kww_technikkatalog import (
    ADAPTER_PARAMETERS,
    DEFAULT_MAPPING_PATH,
    KWW_PRICE_YEAR,
    KWW_SOURCE,
    KWWTechnikkatalogAdapter,
    read_mapping,
)
from energy_technology_catalogs.sources.oep import OEPUnavailable
from energy_technology_catalogs.sources.parsing import (
    normalize_parameter_name,
    parse_german_number,
)


TECH = "Kessel (dezentral)"
A, B = 1500.0, 0.8
SIZES = (10, 20, 50, 100)
OTHER = ("Pumpe_zentral", "Pumpe (zentral)", "HEAT_PUMP", "True", "")
KESSEL = ("Kessel_dezentral", TECH, "GAS_BOILER", "True", "")


@pytest.fixture
def convert(mapping_file, tmp_path):
    """Convert raw rows with a mapping of the given rows."""

    def run(raw, mapping=(KESSEL,)):
        adapter = KWWTechnikkatalogAdapter(
            client=Mock(),
            snapshot_path=tmp_path / "absent.csv",
            mapping_path=mapping_file(mapping),
        )
        return adapter.to_cost_functions(raw)

    return run


def _by_year(result, technology=TECH):
    return {
        f.investment_year: f for f in result.functions if f.technology == technology
    }


def _issues(result, severity):
    return [issue for issue in result.issues if issue.severity == severity]


def _set(raw, parameter, wert, index=0, column="wert"):
    """Set ``column`` of the ``index``-th row whose parameter contains ``parameter``."""
    raw = raw.copy()
    rows = raw.index[raw["parameter"].str.contains(parameter, regex=False)]
    raw.loc[rows[index], column] = wert
    return raw, raw.loc[rows[index], "uid"]


# ----------------------------------------------------------------------
# Building functions
# ----------------------------------------------------------------------


def test_one_function_per_year(convert, raw_rows):
    result = convert(raw_rows())
    assert [f.key for f in result.functions] == [
        CostFunctionKey(TECH, KWW_SOURCE, 2026),
        CostFunctionKey(TECH, KWW_SOURCE, 2030),
    ]
    assert result.issues == []
    function = result.functions[0]
    assert function.technology_type is TechnologyType.GAS_BOILER
    assert function.price_year == KWW_PRICE_YEAR
    assert function.tax_rate == 0.0
    assert function.currency == "EUR"


def test_absolute_power_law(convert, raw_rows):
    functions = _by_year(convert(raw_rows()))
    function = functions[2026]
    assert function.cost_basis is CostBasis.ABSOLUTE
    assert function.form == PowerLaw(0.0, A, B)
    assert function.calculate_cost(20, specific=False) == pytest.approx(
        A * 20**B, rel=1e-9
    )
    assert functions[2030].calculate_cost(20, specific=False) == pytest.approx(
        0.9 * A * 20**B, rel=1e-9
    )


def test_megawatt_rows_are_rescaled_to_kw(convert, raw_rows):
    raw = raw_rows(
        unit="MWth", sizes=(1, 2, 5), share_percent=(30, 30, 30), size_factor=1e3
    )
    result = convert(raw)
    function = _by_year(result)[2026]
    assert function.size_unit == "kW"
    assert function.size_min == 1000
    assert function.size_max == 5000
    assert function.calculate_cost(2000, specific=False) == pytest.approx(
        A * 2000**B, rel=1e-9
    )
    assert result.issues == []


def test_constant_installation_share(convert, raw_rows):
    function = _by_year(convert(raw_rows()))[2026]
    assert function.installation_included is True
    assert function.installation_share == Constant(0.3)


def _support_values(raw, parameter):
    rows = raw[raw["parameter"].str.contains(parameter, regex=False)]
    return [parse_german_number(text) for text in rows["wert"]]


def test_size_dependent_installation_share(convert, raw_rows):
    raw = raw_rows(share_percent=(40, 35, 30, 25))
    result = convert(raw)
    share = _by_year(result)[2026].installation_share
    assert isinstance(share, PiecewiseLinear)
    values = _support_values(raw, "Installationskosten")
    for size, value in zip(SIZES, values):
        assert share.evaluate(size) == pytest.approx(value / 100, rel=1e-12)
    # linear between the neighbours 20 (35 %) and 50 (30 %)
    assert share.evaluate(35) == pytest.approx(0.325, rel=1e-12)
    assert result.issues == []


def test_fixed_om_is_piecewise_linear(convert, raw_rows):
    raw = raw_rows()
    function = _by_year(convert(raw))[2026]
    assert isinstance(function.fixed_om, PiecewiseLinear)
    values = _support_values(raw, "Fixkosten")
    for size, value in zip(SIZES, values):
        assert function.calculate_fixed_om(size, specific=False) == pytest.approx(
            value, rel=1e-12
        )
    assert function.calculate_fixed_om(35, specific=False) == pytest.approx(
        (values[1] + values[2]) / 2, rel=1e-12
    )


def test_share_node_outside_unit_interval_is_not_used(convert, raw_rows):
    result = convert(raw_rows(share_percent=(40, 35, 30, 100)))
    function = _by_year(result)[2026]
    assert function.installation_share is None
    assert function.installation_included is True
    assert [(i.severity, i.parameter) for i in result.issues] == [
        ("warning", "installation_share")
    ]


@pytest.mark.parametrize(
    ("parameter", "key", "field"),
    [
        ("Fixkosten", "fixed_om", "fixed_om"),
        ("Installationskosten", "installation_share", "installation_share"),
    ],
)
def test_equal_size_with_different_values_is_not_used(
    convert, raw_rows, parameter, key, field
):
    raw = raw_rows(share_percent=(40, 35, 30, 25))
    extra = raw[raw["parameter"].str.contains(parameter, regex=False)].head(1)
    extra = extra.assign(uid="again", wert="7")
    result = convert(pd.concat([raw, extra], ignore_index=True))
    assert getattr(_by_year(result)[2026], field) is None
    assert [(i.severity, i.parameter, i.uid) for i in result.issues] == [
        ("warning", key, "again")
    ]


def test_equal_size_with_equal_values_is_merged(convert, raw_rows):
    raw = raw_rows(share_percent=(40, 35, 30, 25))
    extra = raw[raw["parameter"].str.contains("Fixkosten")].head(1)
    result = convert(pd.concat([raw, extra.assign(uid="again")], ignore_index=True))
    assert _by_year(result)[2026].fixed_om.sizes == tuple(SIZES)
    assert result.issues == []


def test_single_share_value_is_constant(convert, raw_rows):
    raw = raw_rows(share_percent=(40, 35, 30, 25))
    shares = raw["parameter"].str.contains("Installationskosten")
    raw = raw.drop(raw.index[shares][1:])
    result = convert(raw)
    assert _by_year(result)[2026].installation_share == Constant(0.4)
    assert result.issues == []


def test_lifetime_range_uncertainty(convert, raw_rows):
    function = _by_year(convert(raw_rows()))[2026]
    assert function.lifetime_a == 20
    assert (function.size_min, function.size_max) == (10, 100)
    assert function.size_unit == "kW"
    assert function.uncertainty_lower == pytest.approx(-0.2)
    assert function.uncertainty_upper == pytest.approx(0.2)


def test_support_values_are_copied_to_all_years(convert, raw_rows):
    functions = _by_year(convert(raw_rows(share_percent=(40, 35, 30, 25))))
    first, later = functions[2026], functions[2030]
    for name in (
        "installation_share",
        "fixed_om",
        "lifetime_a",
        "size_min",
        "size_max",
        "size_unit",
        "uncertainty_lower",
        "uncertainty_upper",
        "installation_included",
    ):
        assert getattr(first, name) == getattr(later, name), name


def test_union_of_tbl_and_plain_rows(convert, raw_rows):
    raw = raw_rows(technologie="X_zentral")
    is_parameter = raw["parameter"].str.startswith("Parameter")
    raw.loc[is_parameter, "technologie"] = "tbl_X_zentral"
    mapping = (
        ("X_zentral", "X (zentral)", "ELECTRIC_BOILER", "True", "support points"),
        ("tbl_X_zentral", "X (zentral)", "ELECTRIC_BOILER", "True", "a and b"),
    )
    result = convert(raw, mapping)
    assert [f.investment_year for f in result.functions] == [2026, 2030]
    assert {f.technology for f in result.functions} == {"X (zentral)"}
    assert result.issues == []


def test_fit_without_parameters(convert, raw_rows):
    raw = raw_rows()
    raw = raw[~raw["parameter"].str.startswith("Parameter")]
    result = convert(raw)
    assert [f.investment_year for f in result.functions] == [2026]
    infos = _issues(result, "info")
    assert len(infos) == 1
    assert "fitted" in infos[0].message
    function = result.functions[0]
    for size in SIZES:
        assert function.calculate_cost(size, specific=False) == pytest.approx(
            A * size**B, rel=1e-5
        )


def test_size_comes_from_size_row(convert, raw_rows):
    sizes = (1.0, 2.0, 2.1, 21.2)
    raw = raw_rows(sizes=sizes, labels=("10", "20", "21", "212"))
    result = convert(raw)
    function = _by_year(result)[2026]
    assert (function.size_min, function.size_max) == (1.0, 21.2)
    assert function.fixed_om.sizes == sizes
    assert result.issues == []


def test_falls_back_to_label_without_size_row(convert, raw_rows):
    result = convert(raw_rows(size_rows=False))
    function = _by_year(result)[2026]
    assert (function.size_min, function.size_max) == (10, 100)
    infos = _issues(result, "info")
    assert [issue.parameter for issue in infos] == ["size"]
    assert result.errors() == []


def test_size_row_in_other_unit_is_ignored(convert, raw_rows):
    raw = raw_rows()
    extra = raw[raw["parameter"] == "Thermische Leistung"].copy()
    extra["einheit"] = "MWth"
    extra["wert"] = "999"
    extra["uid"] = extra["uid"] + "-mw"
    result = convert(pd.concat([raw, extra], ignore_index=True))
    assert _by_year(result)[2026].size_max == 100
    assert result.issues == []


def test_two_size_rows_give_error_issue(convert, raw_rows):
    raw = raw_rows()
    extra = raw[raw["parameter"] == "Thermische Leistung"].head(1).copy()
    extra["uid"] = "duplicate"
    result = convert(pd.concat([raw, extra], ignore_index=True))
    assert result.functions == []
    assert [(e.parameter, e.uid) for e in result.errors()] == [("size", "duplicate")]


@pytest.mark.parametrize("wert", ["0", "k. A."])
def test_size_must_be_positive(convert, raw_rows, wert):
    raw, uid = _set(raw_rows(), "Thermische Leistung", wert)
    result = convert(raw)
    assert result.functions == []
    assert [(e.parameter, e.uid) for e in result.errors()] == [("size", uid)]


def test_unparseable_label_gives_error_issue(convert, raw_rows):
    raw = raw_rows(size_rows=False, labels=("klein", "20", "50", "100"))
    result = convert(raw)
    assert result.functions == []
    assert [e.parameter for e in result.errors()] == ["size"]


# ----------------------------------------------------------------------
# Failures of one technology
# ----------------------------------------------------------------------


def test_mangled_parameter_gives_error_issue(convert, raw_rows):
    kessel, uid = _set(raw_rows(), "Parameter a", "11 222 333 444")
    other = raw_rows(technologie=OTHER[0], first_id=1000)
    result = convert(pd.concat([kessel, other], ignore_index=True), (KESSEL, OTHER))
    assert {f.technology for f in result.functions} == {"Pumpe (zentral)"}
    errors = result.errors()
    assert len(errors) == 1
    assert (errors[0].technology, errors[0].parameter, errors[0].uid) == (
        TECH,
        "parameter_a",
        uid,
    )
    assert "11 222 333 444" in errors[0].message


@pytest.mark.parametrize("unit", ["GWth", "m\ufffd"])
def test_unknown_size_unit_gives_error_issue(convert, raw_rows, unit):
    other = raw_rows(technologie=OTHER[0], first_id=1000)
    raw = pd.concat([raw_rows(unit=unit), other], ignore_index=True)
    result = convert(raw, (KESSEL, OTHER))
    assert {f.technology for f in result.functions} == {"Pumpe (zentral)"}
    errors = result.errors()
    assert [(e.technology, e.parameter) for e in errors] == [(TECH, "size")]
    assert unit in errors[0].message


def test_two_size_units_give_error_issue(convert, raw_rows):
    raw, _ = _set(
        raw_rows(), "Investitionskosten", "MWth", column="dimensionierungseinheit"
    )
    result = convert(raw)
    assert result.functions == []
    assert "more than one size unit" in result.errors()[0].message


def test_non_numeric_value_gives_error_issue(convert, raw_rows):
    raw, uid = _set(raw_rows(), "Investitionskosten", "ab 1.000")
    result = convert(raw)
    assert result.functions == []
    assert [(e.parameter, e.uid) for e in result.errors()] == [
        ("investment_total", uid)
    ]


def test_single_support_point_gives_error_issue(convert, raw_rows):
    result = convert(raw_rows(sizes=(10,), share_percent=(30,)))
    assert result.functions == []
    assert "fewer than 2 support points" in result.errors()[0].message


def test_no_support_points_gives_error_issue(convert, raw_rows):
    raw = raw_rows()
    raw = raw[raw["parameter"].str.startswith("Parameter")]
    result = convert(raw)
    assert result.functions == []
    assert "fewer than 2 support points" in result.errors()[0].message


def test_missing_total_is_skipped(convert, raw_rows):
    raw, uid = _set(raw_rows(), "Investitionskosten", "k. A.", index=3)
    result = convert(raw)
    function = _by_year(result)[2026]
    assert function.size_max == 50
    assert [(i.severity, i.parameter, i.uid) for i in result.issues] == [
        ("info", "investment_total", uid)
    ]


def test_rows_without_numeric_id_are_read(convert, raw_rows):
    raw = raw_rows()
    raw.loc[raw["parameter"] == "Lebensdauer", "id"] = ["x", None, "y", "z"]
    result = convert(raw)
    assert len(result.functions) == 2
    assert result.issues == []


@pytest.mark.parametrize("jahr", ["unbekannt", None])
def test_parameter_without_year_gives_error_issue(convert, raw_rows, jahr):
    raw, uid = _set(raw_rows(), "Parameter b", jahr, column="jahr")
    result = convert(raw)
    assert result.functions == []
    assert [(e.parameter, e.uid) for e in result.errors()] == [("parameter_b", uid)]


def test_repeated_parameter_gives_error_issue(convert, raw_rows):
    raw = raw_rows()
    extra = raw[raw["parameter"] == "Parameter a"].head(1).copy()
    extra["uid"] = "again"
    result = convert(pd.concat([raw, extra], ignore_index=True))
    assert result.functions == []
    assert [(e.parameter, e.uid) for e in result.errors()] == [("parameter_a", "again")]


def test_year_with_missing_parameter_is_skipped(convert, raw_rows):
    raw, _ = _set(raw_rows(), "Parameter b", "k. A.", index=1)
    result = convert(raw)
    assert [f.investment_year for f in result.functions] == [2026]
    warnings = _issues(result, "warning")
    assert [(w.parameter, "2030" in w.message) for w in warnings] == [
        ("parameter_b", True)
    ]


def test_failed_investment_fit_gives_error_issue(convert, raw_rows, monkeypatch):
    raw = raw_rows()
    raw = raw[~raw["parameter"].str.startswith("Parameter")]
    monkeypatch.setattr(kww, "fit_cost_form", Mock(side_effect=RuntimeError("x")))
    result = convert(raw)
    assert result.functions == []
    assert "fit failed" in result.errors()[0].message


def test_invalid_function_gives_error_issue(convert, raw_rows):
    raw = raw_rows()
    raw.loc[raw["parameter"] == "Lebensdauer", "wert"] = "-5"
    result = convert(raw)
    assert result.functions == []
    assert "lifetime_a" in result.errors()[0].message


# ----------------------------------------------------------------------
# Mapping
# ----------------------------------------------------------------------


def test_unmapped_technology_is_reported(convert, raw_rows):
    raw = pd.concat(
        [raw_rows(), raw_rows(technologie="Neu_zentral", first_id=1000)],
        ignore_index=True,
    )
    result = convert(raw)
    assert {f.technology for f in result.functions} == {TECH}
    assert [(i.severity, i.technology) for i in result.issues] == [
        ("warning", "Neu_zentral")
    ]


def test_excluded_technology_is_skipped(convert, raw_rows):
    result = convert(raw_rows(), (KESSEL[:3] + ("False", ""),))
    assert result.functions == []
    assert result.issues == []


def test_packaged_mapping_is_readable():
    mapping = read_mapping(DEFAULT_MAPPING_PATH)
    assert len(mapping) == 42
    assert sum(entry.include for entry in mapping.values()) == 41
    assert mapping["Abfallkessel_zentral"].include is False
    for name in ("PTH_Elektrode_zentral", "PTH_Widerst_zentral"):
        assert mapping[name].technology == mapping[f"tbl_{name}"].technology


@pytest.mark.parametrize(
    ("rows", "match"),
    [
        ((("A_x", "A", "GAS_BOILER", "ja", ""),), "include"),
        ((("A_x", "A", "NO_SUCH_TYPE", "True", ""),), "NO_SUCH_TYPE"),
        ((KESSEL, KESSEL), "twice"),
        (
            (KESSEL, ("Kessel_tbl", TECH, "OIL_BOILER", "True", "")),
            "two technology types",
        ),
        ((("A_x", "A", "GAS_BOILER"),), "3 fields"),
        ((("A_x", "A", "GAS_BOILER", "True", "a", "b"),), "6 fields"),
    ],
)
def test_invalid_mapping_raises(mapping_file, rows, match):
    with pytest.raises(ValueError, match=match):
        read_mapping(mapping_file(rows))


def test_mapping_with_wrong_header_raises(tmp_path):
    path = tmp_path / "mapping.csv"
    path.write_text("name;technology\n", encoding="utf-8")
    with pytest.raises(ValueError, match="header"):
        read_mapping(path)


# ----------------------------------------------------------------------
# Validation and values copied to all years
# ----------------------------------------------------------------------


def test_deviating_support_point_warns(convert, raw_rows):
    raw = raw_rows()
    total = float(A * 50**B * 1.2)
    raw, uid = _set(raw, "Investitionskosten", f"{total:.6f}".replace(".", ","), 2)
    result = convert(raw)
    assert len(result.functions) == 2
    assert [(w.parameter, w.uid) for w in _issues(result, "warning")] == [
        ("investment_total", uid)
    ]


def test_small_deviation_does_not_warn(convert, raw_rows):
    total = float(A * 50**B * 1.09)
    raw, _ = _set(raw_rows(), "Investitionskosten", f"{total:.6f}".replace(".", ","), 2)
    assert _issues(convert(raw), "warning") == []


def test_missing_om_gives_none(convert, raw_rows):
    raw = raw_rows()
    raw.loc[raw["parameter"].str.startswith("Jährliche Fixkosten"), "wert"] = "k. A."
    result = convert(raw)
    function = _by_year(result)[2026]
    assert function.fixed_om is None
    infos = _issues(result, "info")
    assert {issue.parameter for issue in infos} == {"fixed_om"}
    assert result.errors() == []


def test_om_without_per_year_unit_is_accepted(convert, raw_rows):
    raw = raw_rows()
    raw.loc[raw["parameter"].str.startswith("Jährliche Fixkosten"), "einheit"] = "€"
    result = convert(raw)
    assert _by_year(result)[2026].fixed_om is not None
    assert result.issues == []


def test_om_in_other_unit_gives_none(convert, raw_rows):
    raw, _ = _set(raw_rows(), "Jährliche Fixkosten", "€/kW")
    raw, _ = _set(raw, "Jährliche Fixkosten", "€/kW", column="einheit")
    result = convert(raw)
    assert _by_year(result)[2026].fixed_om is None
    assert [(i.severity, i.parameter) for i in result.issues] == [("info", "fixed_om")]


def test_single_om_point_gives_none(convert, raw_rows):
    raw = raw_rows()
    om = raw["parameter"].str.contains("Fixkosten")
    raw = raw.drop(raw.index[om][1:])
    result = convert(raw)
    assert _by_year(result)[2026].fixed_om is None
    assert [(i.severity, i.parameter) for i in result.issues] == [("info", "fixed_om")]


def test_share_in_other_unit_is_not_used(convert, raw_rows):
    raw = raw_rows()
    raw.loc[raw["parameter"].str.contains("Installationskosten"), "einheit"] = "€"
    result = convert(raw)
    function = _by_year(result)[2026]
    assert function.installation_share is None
    assert function.installation_included is True
    assert [(i.severity, i.parameter) for i in result.issues] == [
        ("info", "installation_share")
    ]


def test_missing_share_is_not_used(convert, raw_rows):
    raw = raw_rows()
    raw = raw[~raw["parameter"].str.contains("Installationskosten")]
    result = convert(raw)
    assert _by_year(result)[2026].installation_share is None
    assert [(i.severity, i.parameter) for i in result.issues] == [
        ("info", "installation_share")
    ]


def test_share_leaving_unit_interval_at_range_limit_is_not_used(convert, raw_rows):
    # shares only at 10 and 20; the end segment, extended to 100, falls below 0
    raw = raw_rows(share_percent=(40, 20, 30, 25))
    shares = raw["parameter"].str.contains("Installationskosten")
    raw = raw.drop(raw.index[shares][2:])
    result = convert(raw)
    assert _by_year(result)[2026].installation_share is None
    assert [(i.severity, i.parameter) for i in result.issues] == [
        ("warning", "installation_share")
    ]


def test_share_of_100_percent_is_not_used(convert, raw_rows):
    result = convert(raw_rows(share_percent=(100, 100, 100, 100)))
    assert _by_year(result)[2026].installation_share is None
    assert [(i.severity, i.parameter) for i in result.issues] == [
        ("warning", "installation_share")
    ]


def test_varying_lifetime_warns(convert, raw_rows):
    raw, uid = _set(raw_rows(), "Lebensdauer", "25", index=2)
    result = convert(raw)
    assert _by_year(result)[2026].lifetime_a == 20
    assert [(w.parameter, w.uid) for w in _issues(result, "warning")] == [
        ("lifetime", uid)
    ]


def test_missing_lifetime_gives_none(convert, raw_rows):
    raw = raw_rows()
    raw = raw[raw["parameter"] != "Lebensdauer"]
    result = convert(raw)
    assert _by_year(result)[2026].lifetime_a is None
    assert [(i.severity, i.parameter) for i in result.issues] == [("info", "lifetime")]


def test_uncertainty_issues(convert, raw_rows):
    raw, first = _set(raw_rows(), "Investitionskosten", "-0,2", column="unsicherheit")
    raw, varying = _set(raw, "Investitionskosten", "0,3", 1, column="unsicherheit")
    raw, text = _set(raw, "Investitionskosten", "hoch", 2, column="unsicherheit")
    result = convert(raw)
    function = _by_year(result)[2026]
    assert (function.uncertainty_lower, function.uncertainty_upper) == (-0.2, 0.2)
    assert sorted(w.uid for w in _issues(result, "warning")) == sorted(
        [first, varying, text]
    )


def test_no_uncertainty_gives_zero(convert, raw_rows):
    function = _by_year(convert(raw_rows(uncertainty=None)))[2026]
    assert (function.uncertainty_lower, function.uncertainty_upper) == (0.0, 0.0)


# ----------------------------------------------------------------------
# Input frame, reading and selection
# ----------------------------------------------------------------------


def test_missing_column_raises(convert, raw_rows):
    with pytest.raises(ValueError, match="wert"):
        convert(raw_rows().drop(columns="wert"))


def test_nan_cells_count_as_empty(convert, raw_rows):
    raw = raw_rows().astype(object)
    raw["anmerkungen"] = float("nan")
    assert convert(raw).issues == []


def test_fetch_modes(tmp_path, raw_rows, mapping_file, snapshot_file, caplog):
    raw = raw_rows()
    path = snapshot_file(raw)
    client = Mock()
    adapter = KWWTechnikkatalogAdapter(
        client=client, snapshot_path=path, mapping_path=mapping_file()
    )

    snapshot = adapter.fetch("snapshot")
    client.rows.assert_not_called()
    pd.testing.assert_frame_equal(snapshot, raw)

    records = raw.to_dict("records")
    for record in records:
        record["id"] = int(record["id"])
        record["jahr"] = int(record["jahr"])
    client.rows.return_value = records
    online = adapter.fetch("oep")
    client.rows.assert_called_once_with("kww_technikkatalog_waermeplanung")
    pd.testing.assert_frame_equal(online, raw)

    client.rows.side_effect = OEPUnavailable("down")
    with pytest.raises(OEPUnavailable):
        adapter.fetch("oep")

    with caplog.at_level(logging.WARNING):
        fallback = adapter.fetch("auto")
    pd.testing.assert_frame_equal(fallback, raw)
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "snapshot" in warnings[0].getMessage()

    with pytest.raises(ValueError, match="source"):
        adapter.fetch("web")


def test_fetch_auto_reads_oep_when_available(raw_rows, mapping_file, tmp_path):
    client = Mock()
    client.rows.return_value = raw_rows().to_dict("records")
    adapter = KWWTechnikkatalogAdapter(
        client=client,
        snapshot_path=tmp_path / "absent.csv",
        mapping_path=mapping_file(),
    )
    assert len(adapter.fetch()) == len(raw_rows())


def test_fetch_creates_default_client(monkeypatch, mapping_file, tmp_path):
    fake = Mock()
    fake.return_value.rows.return_value = []
    monkeypatch.setattr(kww, "OEPClient", fake)
    adapter = KWWTechnikkatalogAdapter(mapping_path=mapping_file())
    frame = adapter.fetch("oep")
    fake.assert_called_once_with()
    assert list(frame.columns) == list(kww.RAW_COLUMNS)
    assert frame.empty


def test_missing_snapshot_names_path_and_script(tmp_path):
    adapter = KWWTechnikkatalogAdapter(snapshot_path=tmp_path / "absent.csv")
    with pytest.raises(FileNotFoundError) as error:
        adapter.read_snapshot()
    assert "absent.csv" in str(error.value)
    assert "update_kww_snapshot.py" in str(error.value)


def test_default_paths():
    adapter = KWWTechnikkatalogAdapter()
    assert adapter.mapping_path == DEFAULT_MAPPING_PATH
    assert adapter.snapshot_path.name == "kww_technikkatalog_waermeplanung_v1_1.csv"
    assert adapter.name == "kww_technikkatalog"
    assert adapter.table == "kww_technikkatalog_waermeplanung"


def test_select_rows_keeps_adapter_parameters_only(raw_rows, mapping_file):
    raw = pd.concat(
        [
            raw_rows(),
            raw_rows(technologie="Neu_zentral", first_id=1000),
            raw_rows(technologie="Alt_zentral", first_id=2000),
        ],
        ignore_index=True,
    )
    mapping = (KESSEL, ("Alt_zentral", "Alt (zentral)", "GAS_BOILER", "False", ""))
    adapter = KWWTechnikkatalogAdapter(mapping_path=mapping_file(mapping))
    selected = adapter.select_rows(raw)
    assert list(selected.columns) == list(raw.columns)
    assert set(selected["technologie"]) == {"Kessel_dezentral"}
    keys = {normalize_parameter_name(p) for p in selected["parameter"]}
    assert keys == set(ADAPTER_PARAMETERS)
    expected = raw[(raw["technologie"] == "Kessel_dezentral")]
    expected = expected[expected["parameter"] != "Wirkungsgrad"]
    pd.testing.assert_frame_equal(selected, expected.reset_index(drop=True))
