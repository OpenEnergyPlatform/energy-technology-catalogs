"""Tests of the static HTML explorer; all numbers are invented.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

import dataclasses
import json
import re
from importlib.resources import files

import numpy as np
import pytest

from energy_technology_catalogs.costs.uncertainty import UncertainCostFunction
from energy_technology_catalogs.costs.viz.curves import (
    CurveSettings,
    quantile_multipliers,
)
from energy_technology_catalogs.costs.viz.static import (
    static_payload,
    write_static_explorer,
)

from .conftest import make_function


ATTRIBUTION = {
    "title": "Synthetic catalog",
    "license": "CC-BY-4.0",
    "attribution": "Data: synthetic catalog, invented numbers",
    "url": "https://example.org/synthetic-table/",
}

_DATA = re.compile(
    r'<script type="application/json" id="etc-data">(.*?)</script>', re.DOTALL
)


def _embedded(text: str) -> dict:
    """Payload embedded in a generated page."""
    match = _DATA.search(text)
    assert match is not None
    return json.loads(match.group(1))


def _record(payload: dict, function) -> dict:
    """Payload record of a function."""
    (record,) = [
        item
        for item in payload["functions"]
        if (item["technology"], item["source"], item["investment_year"])
        == (function.technology, function.source, function.investment_year)
    ]
    return record


def test_payload_matches_package(power_fn, absolute_fn):
    settings = CurveSettings()
    payload = static_payload([power_fn, absolute_fn], settings)
    for function in (power_fn, absolute_fn):
        record = _record(payload, function)
        sizes = np.array(record["sizes"])
        for flag, name in (
            (True, "specific_with_installation"),
            (False, "specific_without_installation"),
        ):
            expected = function.calculate_cost(
                sizes, include_tax=True, include_installation=flag
            )
            np.testing.assert_allclose(record[name], expected, rtol=1e-9)
    uncertain = UncertainCostFunction.from_bounds(
        power_fn, settings.distribution, settings.output_mode, settings.coverage
    )
    assert uncertain is not None
    multipliers = quantile_multipliers(
        uncertain,
        settings.quantiles,
        CurveSettings(include_tax=True, include_installation=True),
    )
    assert multipliers is not None
    np.testing.assert_allclose(
        _record(payload, power_fn)["band"],
        [multipliers[settings.quantiles[0]], multipliers[settings.quantiles[1]]],
        rtol=1e-9,
    )
    assert _record(payload, absolute_fn)["band"] is None


def test_payload_own_range_and_fields(power_fn, area_fn, index):
    payload = static_payload([power_fn, area_fn], price_index=index)
    record = _record(payload, power_fn)
    assert record["sizes"][0] == pytest.approx(power_fn.size_min, rel=1e-12)
    assert record["sizes"][-1] == pytest.approx(power_fn.size_max, rel=1e-12)
    assert record["currency"] == "€"
    assert record["label"] == "test_heat_pump | synthetic A | 2025"
    assert record["technology_type_label"] == power_fn.technology_type.label()
    assert record["tax_rate"] == pytest.approx(0.19)
    np.testing.assert_allclose(
        record["fixed_om_specific"],
        power_fn.calculate_fixed_om(np.array(record["sizes"])),
        rtol=1e-9,
    )
    assert _record(payload, area_fn)["fixed_om_specific"] is None
    assert record["color"] != _record(payload, area_fn)["color"]


def test_payload_price_levels_reproduce_factor(power_fn, index):
    payload = static_payload([power_fn], price_index=index)
    levels = payload["price_index"]
    assert min(int(year) for year in levels) == power_fn.price_year
    assert max(int(year) for year in levels) == max(index.rates)
    factor = levels["2025"] / levels[str(power_fn.price_year)]
    assert factor == pytest.approx(index.factor(power_fn.price_year, 2025), rel=1e-9)


def test_payload_is_json_serialisable_and_has_no_nan(registry):
    payload = static_payload(registry)
    text = json.dumps(payload, allow_nan=False)
    assert len(payload["functions"]) == len(registry)
    assert "generated" in payload
    assert json.loads(text)["functions"][0]["id"] == "f0"


def test_html_is_self_contained(registry, tmp_path):
    path = write_static_explorer(
        registry, tmp_path / "page.html", attribution=ATTRIBUTION
    )
    text = path.read_text(encoding="utf-8")
    sources = re.findall(r'<(?:script|link)[^>]*(?:src|href)="([^"]*)"', text)
    assert not [s for s in sources if s.startswith(("http://", "https://"))]
    assert "Plotly" in text
    assert _embedded(text)["functions"]


def test_cdn_variant_links_plotly(power_fn, tmp_path):
    path = write_static_explorer(
        [power_fn], tmp_path / "page.html", include_plotlyjs="cdn"
    )
    text = path.read_text(encoding="utf-8")
    assert re.search(r'<script[^>]*src="https://cdn\.plot\.ly/plotly-[\d.]+', text)
    assert len(text) < 500_000


def test_invalid_plotlyjs_option(power_fn, tmp_path):
    with pytest.raises(ValueError, match="include_plotlyjs"):
        write_static_explorer(
            [power_fn], tmp_path / "page.html", include_plotlyjs="nowhere"
        )


def test_attribution_and_workbook_link_rendered(power_fn, tmp_path):
    path = write_static_explorer(
        [power_fn],
        tmp_path / "page.html",
        include_plotlyjs=False,
        title="Synthetic explorer",
        workbook_href="costs & more.xlsx",
        attribution=ATTRIBUTION,
    )
    text = path.read_text(encoding="utf-8")
    assert "Data: synthetic catalog, invented numbers" in text
    assert 'href="https://example.org/synthetic-table/"' in text
    assert 'href="costs &amp; more.xlsx"' in text
    assert "<title>Synthetic explorer</title>" in text
    assert _embedded(text)["attribution"]["license"] == "CC-BY-4.0"


def test_function_names_are_escaped(tmp_path):
    evil = make_function(technology="</script><b>x", source="a & <i>b</i>")
    path = write_static_explorer([evil], tmp_path / "page.html", include_plotlyjs=False)
    text = path.read_text(encoding="utf-8")
    assert "</script><b>x" not in text
    assert "<i>b</i>" not in text
    record = _embedded(text)["functions"][0]
    assert record["technology"] == "</script><b>x"
    assert record["source"] == "a & <i>b</i>"


def _root_tokens(css: str) -> dict[str, str]:
    """``--etc-*`` variables of the ``:root`` block of a stylesheet."""
    block = re.search(r":root\s*\{(.*?)\}", css, re.DOTALL)
    assert block is not None
    return {
        name: " ".join(value.split())
        for name, value in re.findall(r"(--etc-[\w-]+)\s*:\s*([^;]+);", block.group(1))
    }


def test_static_css_shares_design_tokens():
    viz = files("energy_technology_catalogs.costs.viz")
    app = _root_tokens(
        viz.joinpath("explorer/assets/style.css").read_text(encoding="utf-8")
    )
    static = _root_tokens(
        viz.joinpath("assets/static_explorer.css").read_text(encoding="utf-8")
    )
    assert app
    assert {name: static.get(name) for name in app} == app


# ------------------------------------------------------------------ browser


_COST_TITLE = (
    "() => document.getElementById('etc-plot').layout.annotations"
    ".filter(a => a.name === 'cost-title')[0].text"
)
_CURVES = (
    "() => { const p = document.getElementById('etc-plot');"
    " return p && p.data ? p.data.filter(t => t.meta && t.meta.role === 'curve')"
    " : []; }"
)


@pytest.mark.e2e
class TestBrowser:
    """The generated page opened from ``file://`` in Chromium."""

    @pytest.fixture
    def page(self, browser, registry, tmp_path):
        path = write_static_explorer(
            registry,
            tmp_path / "explorer.html",
            include_plotlyjs=True,
            workbook_href="workbook.xlsx",
            attribution=ATTRIBUTION,
        )
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        errors: list[str] = []
        page.on(
            "console",
            lambda message: (
                errors.append(message.text) if message.type == "error" else None
            ),
        )
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(path.as_uri())
        page.wait_for_function("() => document.body.dataset.ready === '1'")
        yield page
        assert errors == []
        page.close()

    @staticmethod
    def _select_power_fn(page) -> None:
        page.select_option("#etc-technology", label="test_heat_pump")
        page.select_option("#etc-source", label="synthetic A")
        page.wait_for_function(f"() => ({_CURVES})().length === 1")

    def test_selecting_a_technology_draws_traces(self, page):
        page.select_option("#etc-technology", label="test_heat_pump")
        page.wait_for_function(f"() => ({_CURVES})().length >= 1")
        names = page.evaluate(f"() => ({_CURVES})().map(t => t.name)")
        assert names and all("test_heat_pump" in name for name in names)

    def test_quantity_switch_changes_y_title(self, page):
        self._select_power_fn(page)
        title = _COST_TITLE
        before = page.evaluate(title)
        assert before.startswith("Specific investment cost in €/kW")
        page.get_by_role("button", name="Absolute").click()
        page.wait_for_function(f"() => ({title})() !== {json.dumps(before)}")
        assert page.evaluate(title).startswith("Investment cost in €")

    def test_tax_toggle_scales_by_tax_rate(self, page):
        self._select_power_fn(page)
        first = f"() => ({_CURVES})()[0].y[0]"
        net = page.evaluate(first)
        page.check("#etc-tax")
        page.wait_for_function(f"() => ({first})() !== {net!r}")
        gross = page.evaluate(first)
        assert gross / net == pytest.approx(1.19, rel=1e-9)
        assert "incl. VAT" in page.evaluate(_COST_TITLE)

    def test_probe_table_interpolates(self, page, power_fn):
        self._select_power_fn(page)
        page.fill("#etc-probe", "200")
        cell = '#etc-probe-table td[data-column="specific"][data-value]'
        page.wait_for_function(
            f"() => {{ const c = document.querySelector('{cell}');"
            " return c && document.getElementById('etc-probe').value === '200'"
            " && c.closest('tr').dataset.size === '200'; }"
        )
        value = float(page.get_attribute(cell, "data-value"))
        assert value == pytest.approx(float(power_fn.calculate_cost(200.0)), rel=0.01)
        assert "interpolated" in page.inner_text("#etc-probe-table")

    def test_origin_filter_is_hidden_for_one_origin(self, page):
        assert page.locator("#etc-origin-field").is_hidden()
        assert page.locator("#etc-technology").is_visible()  # control

    def test_origin_select_shown_for_two_origins(self, browser, power_fn, tmp_path):
        twin = dataclasses.replace(power_fn, tax_rate=0.07)
        path = write_static_explorer(
            [power_fn, twin], tmp_path / "two.html", origins=["Reading A", "Reading B"]
        )
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        errors: list[str] = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(path.as_uri())
        page.wait_for_function("() => document.body.dataset.ready === '1'")
        assert page.locator("#etc-origin-field").is_visible()
        page.select_option("#etc-technology", label="test_heat_pump")
        page.wait_for_function(f"() => ({_CURVES})().length === 2")
        names = page.evaluate(f"() => ({_CURVES})().map(t => t.name)")
        assert "[Reading A]" in names[0] and "[Reading B]" in names[1]
        page.select_option("#etc-origin", label="Reading B")
        page.wait_for_function(f"() => ({_CURVES})().length === 1")
        assert "[Reading B]" in page.evaluate(f"() => ({_CURVES})()[0].name")
        # "Reset selection" also clears the origin filter
        page.click("#etc-reset")
        page.wait_for_function(f"() => ({_CURVES})().length === 2")
        assert page.input_value("#etc-origin") == ""
        assert errors == []
        page.close()

    def test_frame_and_minor_grid(self, page):
        self._select_power_fn(page)
        axes = (
            "() => { const l = document.getElementById('etc-plot').layout;"
            " return [l.xaxis, l.yaxis].map(a => [a.showline, a.mirror, a.visible,"
            " Boolean(a.minor && a.minor.showgrid)]); }"
        )
        assert page.evaluate(axes) == [[True, True, True, False]] * 2
        page.check("#etc-minor-grid")
        page.wait_for_function(f"() => ({axes})()[0][3] === true")
        assert page.evaluate(axes) == [[True, True, True, True]] * 2

    def test_empty_state_hides_the_axes(self, browser, tmp_path):
        functions = [make_function(source=f"synthetic {n:02d}") for n in range(21)]
        path = write_static_explorer(functions, tmp_path / "many.html")
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        errors: list[str] = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(path.as_uri())
        page.wait_for_function("() => document.body.dataset.ready === '1'")
        layout = page.evaluate(
            "() => { const l = document.getElementById('etc-plot').layout;"
            " return [l.xaxis.visible, l.yaxis.visible,"
            " l.annotations.map(a => a.name || '')]; }"
        )
        # too many functions to plot: only the message, no axes, no cost title
        assert layout == [False, False, [""]]
        assert errors == []
        page.close()

    def test_page_fits_viewport_and_buttons_have_text(self, page):
        self._select_power_fn(page)
        overflow = (
            "() => { const d = document.documentElement;"
            " return [d.scrollHeight - d.clientHeight, d.scrollWidth - d.clientWidth];"
            " }"
        )
        for width in (1280, 1024):
            page.set_viewport_size({"width": width, "height": 800})
            fits = page.evaluate(overflow)
            assert fits[0] <= 0 and fits[1] <= 0, width
        # positive control: below the breakpoint the page may scroll
        page.set_viewport_size({"width": 600, "height": 800})
        assert page.evaluate(overflow)[0] > 0
        page.set_viewport_size({"width": 1280, "height": 800})
        texts = page.evaluate(
            "() => Array.from(document.querySelectorAll('button'))"
            ".map(b => b.textContent.trim())"
        )
        assert len(texts) >= 3
        assert all(texts)
        heights = page.evaluate(
            "() => Array.from(document.querySelectorAll("
            "'.etc-pane--controls select, .etc-pane--controls input.etc-input'))"
            ".filter(e => e.checkVisibility())"  # the origin filter is hidden
            ".map(e => e.getBoundingClientRect().height)"
        )
        assert len(heights) >= 5 and len(set(heights)) == 1


def test_band_is_embedded_also_when_bands_start_hidden(power_fn):
    hidden = static_payload([power_fn], CurveSettings(show_uncertainty=False))
    shown = static_payload([power_fn], CurveSettings(show_uncertainty=True))
    assert hidden["defaults"]["show_uncertainty"] is False
    assert hidden["functions"][0]["band"] is not None
    assert hidden["functions"][0]["band"] == shown["functions"][0]["band"]


def test_payload_carries_origin(power_fn, absolute_fn):
    payload = static_payload([power_fn, absolute_fn], origins=["A", "B"])
    assert [f["origin"] for f in payload["functions"]] == ["A", "B"]
    assert payload["functions"][0]["label"].endswith("[A]")
    plain = static_payload([power_fn, absolute_fn])
    assert [f["origin"] for f in plain["functions"]] == ["", ""]
    assert "[" not in plain["functions"][0]["label"]
    one = static_payload([power_fn, absolute_fn], origins=["A", "A"])
    assert "[" not in one["functions"][0]["label"]
    with pytest.raises(ValueError, match="one entry per function"):
        static_payload([power_fn, absolute_fn], origins=["A"])
    with pytest.raises(ValueError, match="empty text"):
        static_payload([power_fn, absolute_fn], origins=["", "B"])


def test_payload_ids_are_unique_for_equal_keys(power_fn):
    twin = dataclasses.replace(power_fn, tax_rate=0.07)
    functions = static_payload([power_fn, twin], origins=["A", "B"])["functions"]
    assert len({f["id"] for f in functions}) == 2
    assert functions[0]["color"] == functions[1]["color"]
    assert functions[0]["dash"] != functions[1]["dash"]
    assert functions[0]["label"] != functions[1]["label"]
