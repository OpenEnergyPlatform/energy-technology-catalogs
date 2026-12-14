"""Cost curves of cost functions as plain arrays.

A curve holds the specific and the absolute investment cost of one cost
function on a logarithmic size grid, with an optional uncertainty band and
the fixed operation and maintenance cost. Curves are the common input of
the figures, the explorer, the static page and the CSV download; nothing in
this module depends on a plotting library.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT

Method: one vectorized ``calculate_cost`` call per function. Prices are
moved to the target year with ``PriceIndex.factor(price_year, target_year)``.
For the relative output modes the band is the curve times a quantile
multiplier that does not depend on the size; for all other cases the
quantiles are evaluated size by size (analytically where possible,
otherwise from seeded samples).

Ported from the Uni Kassel cost function module v3.0.0 and extended by
fixed operation and maintenance cost and mixed cost bases.
"""

from __future__ import annotations

import logging
import warnings
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from energy_technology_catalogs.costs.collection import FunctionRef
from energy_technology_catalogs.costs.core import CostFunction, CostFunctionKey
from energy_technology_catalogs.costs.forms import CostForm, PiecewiseLinear
from energy_technology_catalogs.costs.inflation import PriceIndex
from energy_technology_catalogs.costs.uncertainty import (
    OutputUncertaintyMode,
    UncertainCostFunction,
)


logger = logging.getLogger(__name__)

_RELATIVE_MODES = (
    OutputUncertaintyMode.RELATIVE,
    OutputUncertaintyMode.RELATIVE_MEAN_PRESERVING,
)


@dataclass(frozen=True)
class CurveSettings:
    """Settings of a curve calculation.

    :param size_min: Lower end of the size grid in the size unit; None uses
        the lower limit of each function.
    :param size_max: Upper end of the size grid; None uses the upper limit
        of each function.
    :param n_points: Number of logarithmically spaced sizes (>= 2); the
        support sizes of piecewise linear forms and the range limits of a
        function are added, so that kinks are drawn exactly.
    :param include_installation: Include planning and installation.
    :param include_tax: Include value-added tax.
    :param extrapolate: Evaluate the functions outside their size range;
        by default the specific cost of the range limit is used there.
    :param target_year: Price year of the result; None keeps the price year
        of each function.
    :param price_index: Price index for the adjustment; None uses
        ``PriceIndex.default()``.
    :param show_uncertainty: Calculate uncertainty bands.
    :param distribution: Distribution built from the relative bounds of a
        function, see ``distribution_from_bounds``.
    :param output_mode: How a deviation is applied to the cost.
    :param coverage: Probability mass between the bounds for unbounded
        distributions.
    :param quantiles: Lower and upper probability level of the band.
    :param n_samples: Samples per size where the band is not analytical.
    :param seed: Seed of the sampled bands.
    :param size_unit: Size unit to plot; None picks the most frequent unit.
    """

    size_min: float | None = None
    size_max: float | None = None
    n_points: int = 60
    include_installation: bool = True
    include_tax: bool = False
    extrapolate: bool = False
    target_year: int | None = None
    price_index: PriceIndex | None = None
    show_uncertainty: bool = True
    distribution: str = "data"
    output_mode: OutputUncertaintyMode = OutputUncertaintyMode.RELATIVE_MEAN_PRESERVING
    coverage: float = 0.90
    quantiles: tuple[float, float] = (0.05, 0.95)
    n_samples: int = 2000
    seed: int = 0
    size_unit: str | None = None


@dataclass(frozen=True)
class Curve:
    """Cost of one function on a size grid.

    :param key: Identity of the function.
    :param function: The cost function.
    :param size_unit: Unit of ``sizes``.
    :param sizes: Sizes in ``size_unit``, increasing.
    :param specific: Cost in currency per size unit at target-year prices.
    :param absolute: Cost in currency at target-year prices.
    :param in_range: False where a size lies outside the size range of the
        function (clamped or extrapolated values).
    :param price_factor: Factor from the price year to the target year.
    :param band_specific: Lower and upper band of ``specific``, or None.
    :param fixed_om_specific: Fixed operation and maintenance cost in
        currency per size unit and year, or None.
    :param support_sizes: Support sizes of a piecewise linear cost form
        inside the grid, or None.
    :param fixed_om_support_sizes: The same for a piecewise linear fixed
        operation and maintenance form.
    :param price_year: Price year of the cost values.
    :param include_installation: Planning and installation are included.
    :param include_tax: Value-added tax is included; False also for a
        function without a tax rate, whose cost stays net.
    :param origin: Name of the data origin the function was loaded from;
        empty if the caller gave none. Two curves may share a key if their
        origins differ.
    """

    key: CostFunctionKey
    function: CostFunction
    size_unit: str
    sizes: np.ndarray
    specific: np.ndarray
    absolute: np.ndarray
    in_range: np.ndarray
    price_factor: float
    band_specific: tuple[np.ndarray, np.ndarray] | None = None
    fixed_om_specific: np.ndarray | None = None
    support_sizes: np.ndarray | None = None
    fixed_om_support_sizes: np.ndarray | None = None
    price_year: int | None = None
    include_installation: bool = True
    include_tax: bool = False
    origin: str = ""

    @property
    def ref(self) -> FunctionRef:
        """Identity of the curve: data origin and function key."""
        return FunctionRef(self.origin, self.key)


def _origins(
    functions: Sequence[CostFunction], origins: Sequence[str] | None
) -> list[str]:
    """One origin name per function; empty names if none are given."""
    if origins is None:
        return [""] * len(functions)
    names = [str(origin) for origin in origins]
    if len(names) != len(functions):
        raise ValueError(
            f"origins needs one entry per function: got {len(names)} for "
            f"{len(functions)} functions."
        )
    return names


def _named(function: CostFunction, origin: str) -> str:
    """Name of a function for a note, with its origin if it has one."""
    return f"'{function.name}' [{origin}]" if origin else f"'{function.name}'"


def size_grid(size_min: float, size_max: float, n_points: int) -> np.ndarray:
    """Logarithmically spaced sizes.

    :param size_min: Smallest size (> 0).
    :param size_max: Largest size (>= ``size_min``).
    :param n_points: Number of sizes (>= 2).
    :return: Sizes from ``size_min`` to ``size_max``, both included.
    :raises ValueError: If the limits are not positive and ordered or
        ``n_points < 2``.
    """
    if not 0 < size_min <= size_max:
        raise ValueError(
            f"Need 0 < size_min <= size_max, got {size_min} and {size_max}."
        )
    if n_points < 2:
        raise ValueError(f"n_points must be >= 2, got {n_points}.")
    grid = np.geomspace(size_min, size_max, n_points)
    grid[0], grid[-1] = size_min, size_max
    return grid


def pick_size_unit(functions: Sequence[CostFunction]) -> str:
    """Most frequent size unit; the first one wins a tie.

    :param functions: Cost functions.
    :return: A size unit, or an empty string without functions.
    """
    counts = Counter(function.size_unit for function in functions)
    return counts.most_common(1)[0][0] if counts else ""


def _uncertain(
    function: CostFunction, settings: CurveSettings
) -> UncertainCostFunction | None:
    """The function with uncertainty, built from its bounds if required."""
    if isinstance(function, UncertainCostFunction):
        has_uncertainty = function.output_uncertainty is not None or bool(
            function.parameter_uncertainty
        )
        return function if has_uncertainty else None
    return UncertainCostFunction.from_bounds(
        function, settings.distribution, settings.output_mode, settings.coverage
    )


def quantile_multipliers(
    function: UncertainCostFunction,
    quantiles: Sequence[float],
    settings: CurveSettings | None = None,
) -> dict[float, float] | None:
    """Ratio of cost quantiles to the cost, where it is the same at all sizes.

    This holds for the relative output modes without random parameters.

    :param function: Uncertain cost function.
    :param quantiles: Probability levels, each in (0, 1).
    :param settings: Flags of the cost calculation.
    :return: Multiplier by probability level, or None if the ratio depends
        on the size or the cost at the reference size is not positive.
    """
    settings = settings or CurveSettings()
    if (
        not function.supports_analytical_quantiles
        or function.output_mode not in _RELATIVE_MODES
    ):
        return None
    size = float(np.sqrt(_positive_low(function) * function.size_max))
    flags = {
        "include_installation": settings.include_installation,
        "include_tax": settings.include_tax,
    }
    cost = function.calculate_cost(size, **flags)
    if not cost > 0:
        return None
    values = function.cost_quantiles(size, quantiles, **flags)
    return {level: value / cost for level, value in values.items()}


def _band(
    function: UncertainCostFunction,
    sizes: np.ndarray,
    specific: np.ndarray,
    settings: CurveSettings,
) -> tuple[np.ndarray, np.ndarray]:
    """Lower and upper band of the specific cost before price adjustment."""
    levels = settings.quantiles
    multipliers = quantile_multipliers(function, levels, settings)
    if multipliers is not None:
        return specific * multipliers[levels[0]], specific * multipliers[levels[1]]
    flags = {
        "include_installation": settings.include_installation,
        "include_tax": settings.include_tax,
        "extrapolate": settings.extrapolate,
    }
    low = np.empty_like(sizes)
    high = np.empty_like(sizes)
    rng = np.random.default_rng(settings.seed)
    for i, size in enumerate(sizes):
        if function.supports_analytical_quantiles:
            values = function.cost_quantiles(float(size), levels, **flags)
            low[i], high[i] = values[levels[0]], values[levels[1]]
        else:
            samples = function.sample_cost(
                float(size), settings.n_samples, rng=rng, **flags
            )
            low[i], high[i] = np.quantile(samples, levels)
    return low, high


def _price_factor(function: CostFunction, settings: CurveSettings) -> float:
    """Factor from the price year of the function to the target year."""
    if settings.target_year is None or function.price_year is None:
        return 1.0
    index = settings.price_index or PriceIndex.default()
    return index.factor(function.price_year, settings.target_year)


def _support_sizes(form: CostForm | None, low: float, high: float) -> np.ndarray:
    """Support sizes of a piecewise linear form within ``[low, high]``."""
    if not isinstance(form, PiecewiseLinear):
        return np.empty(0)
    points = np.asarray(form.sizes, dtype=float)
    return points[(points >= low) & (points <= high)]


LOW_SIZE_FRACTION = 1e-3
"""Smallest plotted size as a fraction of ``size_max`` for a function whose
size range starts at zero (a logarithmic grid needs a positive start)."""


def _positive_low(function: CostFunction) -> float:
    """Lower size limit of a function, replaced by a positive size if zero."""
    if function.size_min > 0:
        return float(function.size_min)
    return float(function.size_max) * LOW_SIZE_FRACTION


def _window(function: CostFunction, settings: CurveSettings) -> tuple[float, float]:
    """Smallest and largest size of the curve of a function.

    A limit of the settings replaces the limit of the function; the result
    can be empty (``low > high``) if only one limit is set and the size
    range of the function lies beyond it.
    """
    low = _positive_low(function) if settings.size_min is None else settings.size_min
    high = function.size_max if settings.size_max is None else settings.size_max
    return float(low), float(high)


def _curve(function: CostFunction, settings: CurveSettings, origin: str = "") -> Curve:
    """Calculate the curve of one function."""
    low, high = _window(function, settings)
    form_support = _support_sizes(function.form, low, high)
    om_support = _support_sizes(function.fixed_om, low, high)
    limits = np.array([function.size_min, function.size_max])
    sizes = np.unique(
        np.concatenate(
            [
                size_grid(low, high, settings.n_points),
                form_support,
                om_support,
                _support_sizes(function.installation_share, low, high),
                limits[(limits > low) & (limits < high)],
            ]
        )
    )
    in_range = (sizes >= function.size_min) & (sizes <= function.size_max)
    factor = _price_factor(function, settings)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        raw = np.asarray(
            function.calculate_cost(
                sizes,
                include_installation=settings.include_installation,
                include_tax=settings.include_tax,
                extrapolate=settings.extrapolate,
            )
        )
        band = None
        uncertain = (
            _uncertain(function, settings) if settings.show_uncertainty else None
        )
        if uncertain is not None:
            band_low, band_high = _band(uncertain, sizes, raw, settings)
            band = (band_low * factor, band_high * factor)
        fixed_om = None
        if function.fixed_om is not None:
            fixed_om = factor * np.asarray(
                function.calculate_fixed_om(sizes, extrapolate=settings.extrapolate)
            )
    specific = raw * factor
    price_year = function.price_year
    if settings.target_year is not None:
        price_year = settings.target_year
    return Curve(
        key=function.key,
        function=function,
        size_unit=function.size_unit,
        sizes=sizes,
        specific=specific,
        absolute=specific * sizes,
        in_range=in_range,
        price_factor=factor,
        band_specific=band,
        fixed_om_specific=fixed_om,
        support_sizes=form_support if form_support.size else None,
        fixed_om_support_sizes=om_support if om_support.size else None,
        price_year=price_year,
        include_installation=settings.include_installation,
        include_tax=settings.include_tax and bool(function.tax_rate),
        origin=origin,
    )


def compute_curves(
    functions: Iterable[CostFunction],
    settings: CurveSettings | None = None,
    *,
    origins: Sequence[str] | None = None,
) -> tuple[list[Curve], list[str]]:
    """Calculate the curves of cost functions with one size unit.

    Functions with another size unit than the active one cannot share the
    size axis; they are left out and named in the notes, as are functions
    whose size range lies outside a size limit of the settings. A size range
    that starts at zero is plotted from ``LOW_SIZE_FRACTION`` of its upper
    limit.

    :param functions: Cost functions.
    :param settings: Settings; None uses the defaults.
    :param origins: Name of the data origin of each function, in the order
        of ``functions``; needed to tell functions with the same key apart.
    :return: The curves in the order of the functions, and notes for the
        user about functions that were left out.
    :raises ValueError: If ``origins`` has another length than ``functions``.
    """
    settings = settings or CurveSettings()
    functions = list(functions)
    names = _origins(functions, origins)
    unit = settings.size_unit or pick_size_unit(functions)
    curves = []
    notes = []
    for function, origin in zip(functions, names):
        if function.size_unit != unit:
            notes.append(
                f"{_named(function, origin)} is not shown: its size unit is "
                f"{function.size_unit}, the plot uses {unit}."
            )
            continue
        low, high = _window(function, settings)
        if low > high:
            notes.append(
                f"{_named(function, origin)} is not shown: its size range "
                f"({function.size_min:g} to {function.size_max:g} {unit}) is "
                "outside the chosen sizes."
            )
            continue
        curves.append(_curve(function, settings, origin))
    return curves, notes


def probe(
    functions: Iterable[CostFunction],
    size: float,
    settings: CurveSettings | None = None,
    *,
    origins: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Cost of several functions at one size.

    :param functions: Cost functions; each is evaluated in its own size unit.
    :param size: Size in the size unit of each function (> 0).
    :param settings: Settings; the size grid entries are ignored.
    :param origins: Name of the data origin of each function, in the order
        of ``functions``.
    :return: One row per function with the columns ``origin`` (empty
        without ``origins``), ``technology``, ``source``,
        ``investment_year``, ``size``, ``size_unit``, ``specific``,
        ``absolute``, ``specific_low``, ``specific_high``,
        ``fixed_om_specific`` and ``extrapolated`` (True outside the size
        range); cost at target-year prices, missing values as NaN.
    :raises ValueError: If ``origins`` has another length than ``functions``.
    """
    settings = settings or CurveSettings()
    functions = list(functions)
    rows = []
    for function, origin in zip(functions, _origins(functions, origins)):
        factor = _price_factor(function, settings)
        sizes = np.array([float(size)])
        flags = {
            "include_installation": settings.include_installation,
            "include_tax": settings.include_tax,
            "extrapolate": settings.extrapolate,
        }
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            specific = np.asarray(function.calculate_cost(sizes, **flags))
            low = high = np.nan
            uncertain = (
                _uncertain(function, settings) if settings.show_uncertainty else None
            )
            if uncertain is not None:
                band = _band(uncertain, sizes, specific, settings)
                low, high = band[0][0] * factor, band[1][0] * factor
            fixed_om = np.nan
            if function.fixed_om is not None:
                fixed_om = factor * float(
                    function.calculate_fixed_om(
                        float(size), extrapolate=settings.extrapolate
                    )
                )
        value = float(specific[0]) * factor
        rows.append(
            {
                "origin": origin,
                "technology": function.technology,
                "source": function.source,
                "investment_year": function.investment_year,
                "size": float(size),
                "size_unit": function.size_unit,
                "specific": value,
                "absolute": value * float(size),
                "specific_low": low,
                "specific_high": high,
                "fixed_om_specific": fixed_om,
                "extrapolated": not function.size_min <= size <= function.size_max,
            }
        )
    return pd.DataFrame(rows, columns=PROBE_COLUMNS)


PROBE_COLUMNS = [
    "origin",
    "technology",
    "source",
    "investment_year",
    "size",
    "size_unit",
    "specific",
    "absolute",
    "specific_low",
    "specific_high",
    "fixed_om_specific",
    "extrapolated",
]

FRAME_COLUMNS = [
    "origin",
    "technology",
    "source",
    "investment_year",
    "size",
    "size_unit",
    "specific",
    "absolute",
    "specific_low",
    "specific_high",
    "fixed_om_specific",
    "in_range",
]


def curves_to_frame(curves: Sequence[Curve]) -> pd.DataFrame:
    """Long table of curves, e.g. for a CSV file.

    :param curves: Curves from :func:`compute_curves`.
    :return: One row per function and size with the columns ``origin``
        (empty for curves without one), ``technology``, ``source``,
        ``investment_year``, ``size``, ``size_unit``, ``specific``,
        ``absolute``, ``specific_low``, ``specific_high``,
        ``fixed_om_specific`` and ``in_range``; missing values as NaN.
    """
    frames = []
    for curve in curves:
        nan = np.full(curve.sizes.shape, np.nan)
        low, high = curve.band_specific or (nan, nan)
        frames.append(
            pd.DataFrame(
                {
                    "origin": curve.origin,
                    "technology": curve.key.technology,
                    "source": curve.key.source,
                    "investment_year": curve.key.investment_year,
                    "size": curve.sizes,
                    "size_unit": curve.size_unit,
                    "specific": curve.specific,
                    "absolute": curve.absolute,
                    "specific_low": low,
                    "specific_high": high,
                    "fixed_om_specific": (
                        nan
                        if curve.fixed_om_specific is None
                        else curve.fixed_om_specific
                    ),
                    "in_range": curve.in_range,
                }
            )
        )
    if not frames:
        return pd.DataFrame(columns=FRAME_COLUMNS)
    return pd.concat(frames, ignore_index=True)[FRAME_COLUMNS]
