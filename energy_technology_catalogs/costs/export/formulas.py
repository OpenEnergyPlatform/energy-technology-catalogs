"""Excel formula builders for function forms and distribution quantiles.

Each builder returns an English Excel expression without the leading ``=``,
built from cell references given as strings, so the same text works in Excel
and LibreOffice. :data:`FORM_FORMULAS` holds one builder per
:attr:`CostForm.kind`; a new form needs one entry there.

Functions introduced after Excel 2007 carry the ``_xlfn.`` prefix that the
file format requires (``_xlfn.NORM.S.INV``).

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence

from energy_technology_catalogs.costs.uncertainty import DistributionKind


logger = logging.getLogger(__name__)

_NORM_S_INV = "_xlfn.NORM.S.INV"


def _power_law(size: str, p: Sequence[str]) -> str:
    return f"{p[0]}+{p[1]}*{size}^{p[2]}"


def _linear(size: str, p: Sequence[str]) -> str:
    return f"{p[0]}+{p[1]}*{size}"


def _polynomial(size: str, p: Sequence[str]) -> str:
    terms = [p[0]]
    for power, coefficient in enumerate(p[1:], start=1):
        terms.append(
            f"{coefficient}*{size}" if power == 1 else f"{coefficient}*{size}^{power}"
        )
    return "+".join(terms)


def _logarithmic(size: str, p: Sequence[str]) -> str:
    return f"{p[0]}+{p[1]}*LN({size})"


def _exponential(size: str, p: Sequence[str]) -> str:
    return f"{p[0]}+{p[1]}*EXP({p[2]}*{size})"


def _constant(size: str, p: Sequence[str]) -> str:
    return p[0]


def _piecewise_linear(size: str, x: str, y: str) -> str:
    # segment index as in PiecewiseLinear: last support size <= size, end
    # segments extended linearly
    k = f"MAX(1,MIN(COUNT({x})-1,IFERROR(MATCH({size},{x},1),1)))"
    return (
        f"INDEX({y},{k})+({size}-INDEX({x},{k}))"
        f"*(INDEX({y},{k}+1)-INDEX({y},{k}))"
        f"/(INDEX({x},{k}+1)-INDEX({x},{k}))"
    )


FORM_FORMULAS: dict[str, Callable[..., str]] = {
    "power_law": _power_law,
    "linear": _linear,
    "polynomial": _polynomial,
    "logarithmic": _logarithmic,
    "exponential": _exponential,
    "constant": _constant,
    "piecewise_linear": _piecewise_linear,
}
"""Formula builder per form kind; keys are :attr:`CostForm.kind`."""

_PARAMETER_COUNT: dict[str, int] = {
    "power_law": 3,
    "linear": 2,
    "logarithmic": 2,
    "exponential": 3,
    "constant": 1,
}


def form_formula(
    kind: str,
    size: str,
    params: Sequence[str],
    table: tuple[str, str] | None = None,
) -> str:
    """Excel expression of a function form.

    :param kind: :attr:`CostForm.kind` of the form.
    :param size: Cell reference (or expression) of the size, in the size unit
        of the cost function.
    :param params: Cell references of the parameters in the order of
        :meth:`CostForm.parameters`; ignored for ``"piecewise_linear"``.
    :param table: ``(sizes_range, values_range)`` of the support points for
        ``"piecewise_linear"``; ranges of equal length, sizes increasing.
    :return: Expression without the leading ``=``; its value is in the unit
        of the form output.
    :raises ValueError: For an unknown kind, a wrong number of parameters or
        a piecewise linear form without ``table``.
    """
    if kind not in FORM_FORMULAS:
        raise ValueError(
            f"No Excel formula for the form kind {kind!r}; "
            f"known kinds: {sorted(FORM_FORMULAS)}."
        )
    if kind == "piecewise_linear":
        if table is None:
            raise ValueError("A piecewise_linear formula needs the support table.")
        return _piecewise_linear(size, *table)
    expected = _PARAMETER_COUNT.get(kind)
    if (expected is not None and len(params) != expected) or not params:
        raise ValueError(
            f"A {kind} formula needs {expected or 'at least 1'} parameters, "
            f"got {len(params)}."
        )
    return FORM_FORMULAS[kind](size, params)


def quantile_formula(kind: DistributionKind, q: str, d: Sequence[str]) -> str:
    """Excel expression of the quantile function of a distribution.

    :param kind: Distribution kind.
    :param q: Cell reference of the probability level, in (0, 1).
    :param d: Cell references of the distribution values: uniform ``lower,
        upper``; triangular ``lower, mode, upper``; normal and lognormal
        ``mean, std_dev`` (of the logarithm for lognormal); Laplace ``mean,
        scale``; deterministic ``mean``.
    :return: Expression without the leading ``=``, in the unit of the
        distribution.
    :raises ValueError: For a kind without a closed form here.
    """
    if kind is DistributionKind.UNIFORM:
        lo, hi = d[0], d[1]
        return f"{lo}+({hi}-{lo})*{q}"
    if kind is DistributionKind.TRIANGULAR:
        lo, mode, hi = d[0], d[1], d[2]
        return (
            f"IF({q}<({mode}-{lo})/({hi}-{lo}),"
            f"{lo}+SQRT({q}*({hi}-{lo})*({mode}-{lo})),"
            f"{hi}-SQRT((1-{q})*({hi}-{lo})*({hi}-{mode})))"
        )
    if kind is DistributionKind.NORMAL:
        return f"{d[0]}+{d[1]}*{_NORM_S_INV}({q})"
    if kind is DistributionKind.LOGNORMAL:
        return f"EXP({d[0]}+{d[1]}*{_NORM_S_INV}({q}))"
    if kind is DistributionKind.LAPLACE:
        return f"{d[0]}-{d[1]}*SIGN({q}-0.5)*LN(1-2*ABS({q}-0.5))"
    if kind is DistributionKind.DETERMINISTIC:
        return d[0]
    raise ValueError(f"No quantile formula for {kind!r}.")  # pragma: no cover
