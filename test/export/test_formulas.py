"""Tests of the Excel formula builders.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import pytest

from energy_technology_catalogs.costs import DistributionKind
from energy_technology_catalogs.costs.export import (
    FORM_FORMULAS,
    form_formula,
    quantile_formula,
)
from energy_technology_catalogs.costs.forms import FORM_KINDS


P3 = ["$R$2", "$S$2", "$T$2"]


def test_every_form_kind_has_builder():
    assert set(FORM_FORMULAS) == set(FORM_KINDS)


def test_power_law_formula():
    assert form_formula("power_law", "D5", P3) == "$R$2+$S$2*D5^$T$2"


def test_linear_formula():
    assert form_formula("linear", "D5", P3[:2]) == "$R$2+$S$2*D5"


def test_polynomial_formula():
    assert form_formula("polynomial", "D5", P3) == "$R$2+$S$2*D5+$T$2*D5^2"
    assert form_formula("polynomial", "D5", P3[:1]) == "$R$2"


def test_logarithmic_formula():
    assert form_formula("logarithmic", "D5", P3[:2]) == "$R$2+$S$2*LN(D5)"


def test_exponential_formula():
    assert form_formula("exponential", "D5", P3) == "$R$2+$S$2*EXP($T$2*D5)"


def test_constant_formula():
    assert form_formula("constant", "D5", P3[:1]) == "$R$2"


def test_piecewise_formula_uses_index_match():
    x, y = "Tables!$D$2:$F$2", "Tables!$D$3:$F$3"
    k = f"MAX(1,MIN(COUNT({x})-1,IFERROR(MATCH(D5,{x},1),1)))"
    expected = (
        f"INDEX({y},{k})+(D5-INDEX({x},{k}))"
        f"*(INDEX({y},{k}+1)-INDEX({y},{k}))"
        f"/(INDEX({x},{k}+1)-INDEX({x},{k}))"
    )
    assert form_formula("piecewise_linear", "D5", [], table=(x, y)) == expected


def test_piecewise_formula_needs_table():
    with pytest.raises(ValueError, match="table"):
        form_formula("piecewise_linear", "D5", [])


def test_unknown_kind_raises():
    with pytest.raises(ValueError, match="spline"):
        form_formula("spline", "D5", P3)


def test_wrong_parameter_count_raises():
    with pytest.raises(ValueError, match="power_law"):
        form_formula("power_law", "D5", P3[:2])


def test_uniform_quantile():
    assert quantile_formula(DistributionKind.UNIFORM, "q", ["a", "b"]) == "a+(b-a)*q"


def test_triangular_quantile():
    assert quantile_formula(DistributionKind.TRIANGULAR, "q", ["a", "m", "b"]) == (
        "IF(q<(m-a)/(b-a),a+SQRT(q*(b-a)*(m-a)),b-SQRT((1-q)*(b-a)*(b-m)))"
    )


def test_normal_quantile():
    assert (
        quantile_formula(DistributionKind.NORMAL, "q", ["mu", "sd"])
        == "mu+sd*_xlfn.NORM.S.INV(q)"
    )


def test_laplace_quantile():
    assert (
        quantile_formula(DistributionKind.LAPLACE, "q", ["mu", "b"])
        == "mu-b*SIGN(q-0.5)*LN(1-2*ABS(q-0.5))"
    )


def test_lognormal_and_deterministic_quantile():
    assert (
        quantile_formula(DistributionKind.LOGNORMAL, "q", ["mu", "sd"])
        == "EXP(mu+sd*_xlfn.NORM.S.INV(q))"
    )
    assert quantile_formula(DistributionKind.DETERMINISTIC, "q", ["mu"]) == "mu"
