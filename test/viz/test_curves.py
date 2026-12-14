"""Tests of the curve calculation against direct calls of the cost functions.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

import dataclasses
import warnings

import numpy as np
import pytest

from energy_technology_catalogs.costs import (
    Distribution,
    DistributionKind,
    OutputUncertaintyMode,
    UncertainCostFunction,
)
from energy_technology_catalogs.costs.viz.curves import (
    FRAME_COLUMNS,
    PROBE_COLUMNS,
    CurveSettings,
    compute_curves,
    curves_to_frame,
    pick_size_unit,
    probe,
    quantile_multipliers,
    size_grid,
)

from .conftest import make_function


REL = 1e-9


def one_curve(function, **settings):
    curves, notes = compute_curves([function], CurveSettings(**settings))
    assert notes == []
    return curves[0]


def test_size_grid_is_logarithmic_with_exact_ends():
    grid = size_grid(10.0, 1000.0, 5)
    assert grid[0] == 10.0 and grid[-1] == 1000.0
    assert np.diff(np.log(grid)) == pytest.approx(np.log(10**0.5))
    with pytest.raises(ValueError):
        size_grid(0.0, 10.0, 5)
    with pytest.raises(ValueError):
        size_grid(1.0, 10.0, 1)


def test_curve_matches_calculate_cost(all_kinds):
    for function in all_kinds:
        curve = one_curve(function)
        assert len(curve.sizes) >= 60
        assert curve.specific == pytest.approx(
            function.calculate_cost(curve.sizes), rel=REL
        )
        assert curve.absolute == pytest.approx(
            function.calculate_cost(curve.sizes, specific=False), rel=REL
        )
        assert curve.in_range.all()
        assert curve.price_factor == 1.0


def test_mixed_bases_share_one_axis(power_fn, absolute_fn):
    curves, notes = compute_curves([power_fn, absolute_fn])
    assert notes == []
    for curve, function in zip(curves, [power_fn, absolute_fn]):
        assert curve.key == function.key
        assert curve.specific == pytest.approx(
            function.calculate_cost(curve.sizes), rel=REL
        )
        assert curve.absolute == pytest.approx(
            function.calculate_cost(curve.sizes, specific=False), rel=REL
        )


@pytest.mark.parametrize("include_tax", [True, False])
@pytest.mark.parametrize("include_installation", [True, False])
def test_flags_passed_through(power_fn, absolute_fn, include_tax, include_installation):
    flags = dict(include_tax=include_tax, include_installation=include_installation)
    for function in (power_fn, absolute_fn):
        curve = one_curve(function, **flags)
        assert curve.specific == pytest.approx(
            function.calculate_cost(curve.sizes, **flags), rel=REL
        )


def test_price_factor(power_fn, index):
    curve = one_curve(power_fn, target_year=2025, price_index=index)
    factor = index.factor(2020, 2025)
    assert factor > 1.0
    assert curve.price_factor == pytest.approx(factor, rel=REL)
    assert curve.specific == pytest.approx(
        power_fn.calculate_cost(curve.sizes) * factor, rel=REL
    )
    assert curve.fixed_om_specific == pytest.approx(
        power_fn.calculate_fixed_om(curve.sizes) * factor, rel=REL
    )


def test_grid_and_range_mask(power_fn):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        clamped = one_curve(power_fn, size_min=1.0, size_max=5000.0)
    assert clamped.sizes[0] == 1.0 and clamped.sizes[-1] == 5000.0
    assert not clamped.in_range[0] and not clamped.in_range[-1]
    inside = (clamped.sizes >= 10.0) & (clamped.sizes <= 1000.0)
    assert (clamped.in_range == inside).all()
    assert clamped.specific[0] == pytest.approx(power_fn.calculate_cost(10.0), rel=REL)
    assert clamped.absolute[0] == pytest.approx(
        power_fn.calculate_cost(10.0) * 1.0, rel=REL
    )

    extrapolated = one_curve(power_fn, size_min=1.0, size_max=5000.0, extrapolate=True)
    assert extrapolated.specific == pytest.approx(
        power_fn.calculate_cost(extrapolated.sizes, extrapolate=True), rel=REL
    )


def test_band_from_multipliers(power_fn):
    curve = one_curve(power_fn)
    uncertain = UncertainCostFunction.from_bounds(power_fn)
    low, high = curve.band_specific
    for i in (0, 30, 59):
        expected = uncertain.cost_quantiles(float(curve.sizes[i]), [0.05, 0.95])
        assert low[i] == pytest.approx(expected[0.05], rel=REL)
        assert high[i] == pytest.approx(expected[0.95], rel=REL)
    assert (low < curve.specific).all() and (high > curve.specific).all()


@pytest.mark.parametrize(
    "mode", [OutputUncertaintyMode.ABSOLUTE, OutputUncertaintyMode.DIRECT]
)
def test_no_multipliers_for_size_dependent_modes(power_fn, mode):
    uncertain = UncertainCostFunction.from_bounds(power_fn, mode=mode)
    assert quantile_multipliers(uncertain, [0.05, 0.95]) is None
    curve = one_curve(uncertain)
    expected = uncertain.cost_quantiles(float(curve.sizes[7]), [0.05, 0.95])
    assert curve.band_specific[0][7] == pytest.approx(expected[0.05], rel=REL)
    assert curve.band_specific[1][7] == pytest.approx(expected[0.95], rel=REL)


def test_no_band_without_bounds(power_fn, absolute_fn):
    assert one_curve(absolute_fn).band_specific is None
    assert one_curve(power_fn, show_uncertainty=False).band_specific is None


def test_sampled_band_is_seeded(power_fn):
    values = {f.name: getattr(power_fn, f.name) for f in dataclasses.fields(power_fn)}
    sampled = UncertainCostFunction(
        **values,
        parameter_uncertainty={
            "coefficient": Distribution(
                DistributionKind.NORMAL, mean=3000.0, std_dev=200.0
            )
        },
    )
    settings = dict(n_points=5, n_samples=300, seed=7)
    first = one_curve(sampled, **settings).band_specific
    second = one_curve(sampled, **settings).band_specific
    other = one_curve(sampled, **{**settings, "seed": 8}).band_specific
    assert (first[0] == second[0]).all() and (first[1] == second[1]).all()
    assert (first[0] != other[0]).any()
    assert (first[0] < first[1]).all()


def test_fixed_om(power_fn, absolute_fn):
    curve = one_curve(power_fn)
    assert curve.fixed_om_specific == pytest.approx(
        power_fn.calculate_fixed_om(curve.sizes), rel=REL
    )
    assert one_curve(absolute_fn).fixed_om_specific is None


def test_support_points(all_kinds, power_fn):
    piecewise = all_kinds[-1]
    assert list(one_curve(piecewise).support_sizes) == [10.0, 100.0, 1000.0]
    assert list(one_curve(piecewise, size_min=50.0).support_sizes) == [100.0, 1000.0]
    assert one_curve(power_fn).support_sizes is None


def test_other_units_dropped_with_note(power_fn, area_fn, absolute_fn):
    curves, notes = compute_curves([power_fn, area_fn, absolute_fn])
    assert [curve.key for curve in curves] == [power_fn.key, absolute_fn.key]
    assert len(notes) == 1
    assert area_fn.name in notes[0] and "m2" in notes[0] and "kW" in notes[0]

    curves, notes = compute_curves([power_fn, area_fn], CurveSettings(size_unit="m2"))
    assert [curve.key for curve in curves] == [area_fn.key]
    assert pick_size_unit([area_fn, power_fn]) == "m2"
    assert compute_curves([]) == ([], [])


def test_probe_values(power_fn, absolute_fn, index):
    settings = CurveSettings(target_year=2025, price_index=index)
    table = probe([power_fn, absolute_fn], 200.0, settings)
    assert list(table.columns) == PROBE_COLUMNS
    factor = index.factor(2020, 2025)
    first = table.iloc[0]
    assert first["specific"] == pytest.approx(
        power_fn.calculate_cost(200.0) * factor, rel=REL
    )
    assert first["absolute"] == pytest.approx(first["specific"] * 200.0, rel=REL)
    uncertain = UncertainCostFunction.from_bounds(power_fn)
    expected = uncertain.cost_quantiles(200.0, [0.05, 0.95])
    assert first["specific_low"] == pytest.approx(expected[0.05] * factor, rel=REL)
    assert first["specific_high"] == pytest.approx(expected[0.95] * factor, rel=REL)
    assert first["fixed_om_specific"] == pytest.approx(
        power_fn.calculate_fixed_om(200.0) * factor, rel=REL
    )
    assert not first["extrapolated"]
    second = table.iloc[1]
    assert np.isnan(second["specific_low"]) and np.isnan(second["fixed_om_specific"])


def test_probe_outside_range_flag(power_fn):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        table = probe([power_fn], 5000.0)
    assert table.loc[0, "extrapolated"]
    assert table.loc[0, "specific"] == pytest.approx(
        power_fn.calculate_cost(1000.0), rel=REL
    )
    assert list(probe([], 10.0).columns) == PROBE_COLUMNS


def test_curves_to_frame_columns(power_fn, absolute_fn):
    curves, _ = compute_curves([power_fn, absolute_fn], CurveSettings(n_points=4))
    frame = curves_to_frame(curves)
    assert list(frame.columns) == FRAME_COLUMNS
    first = len(curves[0].sizes)
    assert len(frame) == first + len(curves[1].sizes)
    assert frame["specific"].iloc[:first].to_list() == pytest.approx(curves[0].specific)
    assert frame["specific_low"].iloc[first:].isna().all()
    assert list(curves_to_frame([]).columns) == FRAME_COLUMNS


def test_size_range_from_zero_is_plotted():
    function = make_function(size_min=0.0, size_max=1000.0, uncertainty_lower=-0.1)
    function = dataclasses.replace(function, uncertainty_upper=0.1)
    curve = one_curve(function)
    assert curve.sizes[0] == pytest.approx(1.0) and curve.sizes[-1] == 1000.0
    assert curve.band_specific is not None
    assert np.all(np.isfinite(curve.specific))


def test_same_key_from_two_origins_gives_two_curves(power_fn):
    other = dataclasses.replace(power_fn, tax_rate=0.07)
    assert other.key == power_fn.key
    curves, notes = compute_curves([power_fn, other], origins=["A", "B"])
    assert notes == []
    assert [curve.ref.origin for curve in curves] == ["A", "B"]
    assert curves[0].ref.key == curves[1].ref.key == power_fn.key
    assert curves[0].ref != curves[1].ref
    for curve, function in zip(curves, [power_fn, other]):
        assert curve.specific == pytest.approx(
            function.calculate_cost(curve.sizes), rel=REL
        )
    assert not np.allclose(curves[0].specific, curves[1].specific)

    with pytest.raises(ValueError, match="one entry per function"):
        compute_curves([power_fn, other], origins=["A"])
    with pytest.raises(ValueError, match="one entry per function"):
        probe([power_fn, other], 100.0, origins=["A"])
    plain, _ = compute_curves([power_fn])
    assert plain[0].origin == "" and plain[0].ref.key == power_fn.key


def test_frames_carry_the_origin(power_fn, area_fn):
    curves, notes = compute_curves([power_fn, area_fn], origins=["A", "B"])
    assert len(notes) == 1 and "[B]" in notes[0]
    frame = curves_to_frame(curves)
    assert frame.columns[0] == "origin" and set(frame["origin"]) == {"A"}
    table = probe([power_fn, area_fn], 100.0, origins=["A", "B"])
    assert table.columns[0] == "origin" and list(table["origin"]) == ["A", "B"]
    assert list(probe([power_fn], 100.0)["origin"]) == [""]


def test_function_outside_a_size_limit_is_left_out_with_note(power_fn):
    far = make_function(technology="test_large", size_min=2000.0, size_max=9000.0)
    curves, notes = compute_curves([power_fn, far], CurveSettings(size_max=1500.0))
    assert [curve.key for curve in curves] == [power_fn.key]
    assert len(notes) == 1
    assert "test_large" in notes[0] and "outside the chosen sizes" in notes[0]
