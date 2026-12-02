"""Browser tests of the explorer app; all numbers are invented.

They need Playwright with Chromium and are skipped without it. Each test
waits on a visible condition, never on a time, and ends with the check that
the browser console shows no error. Set ``ETC_SHOTS`` to a folder to get the
four screenshots of the layout review.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

import os
import socket
import threading
import time
import urllib.request
from pathlib import Path

import pytest

from energy_technology_catalogs.costs.viz.explorer import create_app


pytestmark = pytest.mark.e2e

TRACES = (
    "() => { const g = document.querySelector('#main-graph .js-plotly-plot');"
    " return g && g.data ? g.data.filter(t => t.meta && t.meta.role === 'curve').length"
    " : 0; }"
)
ROWS = "#selection-rows .etc-row"
POINTS = "10; 1687\n100; 949\n1000; 533"

GEOMETRY = """
() => {
  const box = (e) => e.getBoundingClientRect();
  const visible = (e) => e.offsetParent !== null && e.checkVisibility();
  const doc = document.documentElement;
  const panes = [...document.querySelectorAll('.etc-pane')].map(box);
  const controls = [...document.querySelectorAll(
    '.etc-input, .etc-dropdown, .etc-button:not(.etc-button--plain)')].filter(visible);
  const wide = [];
  for (const pane of document.querySelectorAll('.etc-pane')) {
    const right = box(pane).right + 1;
    const bottom = box(pane).bottom + 1;
    for (const e of pane.querySelectorAll(
        '.etc-form, .etc-scroll, .etc-plot, .etc-tabs, .etc-preview')) {
      if (visible(e) && (box(e).right > right || box(e).bottom > bottom)) {
        wide.push(e.className);
      }
    }
  }
  const graph = box(document.querySelector('#main-graph .js-plotly-plot'));
  const holder = box(document.querySelector('.etc-plot'));
  return {
    scrolls: doc.scrollWidth > window.innerWidth || doc.scrollHeight > window.innerHeight,
    heights: [...new Set(controls.map(e => Math.round(box(e).height)))],
    wide: wide,
    plotTop: Math.round(panes[1].top - panes[0].top),
    paneBottom: Math.round(panes[2].bottom - panes[0].bottom),
    paneLeft: Math.round(panes[2].left - panes[1].left),
    graphGap: Math.round(holder.width - graph.width),
    unlabelled: [...document.querySelectorAll('button')].filter(
      b => visible(b) && !b.textContent.trim() && !b.classList.contains('dash-dropdown')).length,
  };
}
"""


@pytest.fixture(scope="module")
def server(module_registry):
    """Explorer with the synthetic registry on a free local port."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    app = create_app(module_registry)
    thread = threading.Thread(
        target=lambda: app.run(port=port, debug=False), daemon=True
    )
    thread.start()
    url = f"http://127.0.0.1:{port}/"
    deadline = time.monotonic() + 20
    while True:
        try:
            urllib.request.urlopen(url, timeout=1).close()
            break
        except OSError:
            if time.monotonic() > deadline:
                raise
    return url


@pytest.fixture(scope="module")
def module_registry():
    """Synthetic registry for the module-wide server (as fixture ``registry``)."""
    from energy_technology_catalogs.costs import (
        Constant,
        CostBasis,
        CostFunctionRegistry,
        PiecewiseLinear,
        PowerLaw,
    )

    from .conftest import make_function

    registry = CostFunctionRegistry()
    registry.add(
        make_function(
            fixed_om=PiecewiseLinear.from_points([10, 100, 1000], [40, 25, 15]),
            installation_included=True,
            installation_share=Constant(0.3),
            tax_rate=0.19,
            uncertainty_lower=-0.2,
            uncertainty_upper=0.2,
        )
    )
    registry.add(
        make_function(
            source="synthetic B",
            form=PowerLaw(0.0, 5000.0, 0.8),
            cost_basis=CostBasis.ABSOLUTE,
        )
    )
    registry.add(
        make_function(technology="test_boiler", investment_year=2030, tax_rate=0.19)
    )
    return registry


@pytest.fixture
def page(browser, server):
    page = browser.new_page(viewport={"width": 1280, "height": 800})
    errors: list[str] = []
    page.on(
        "console",
        lambda message: (
            errors.append(message.text) if message.type == "error" else None
        ),
    )
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(server)
    page.wait_for_selector(ROWS)
    page.wait_for_function("() => document.querySelector('#status').textContent !== ''")
    yield page
    assert errors == []
    page.close()


def _choose(page, row: int, text: str) -> None:
    """Pick the technology whose option starts with ``text`` in a row."""
    page.locator(ROWS).nth(row).locator(".etc-dropdown").first.click()
    page.get_by_role("option").filter(has_text=text).first.click()


def _wait_traces(page, count: int) -> None:
    page.wait_for_function(f"() => ({TRACES})() === {count}")


def test_select_plot_download(page):
    assert page.evaluate(TRACES) == 0  # control: nothing is plotted at the start
    _choose(page, 0, "test_heat_pump")
    _wait_traces(page, 2)
    assert "2 functions shown" in page.inner_text("#plot-note")
    page.click("#details-tab-export")
    with page.expect_download() as download:
        page.click("#export-csv")
    text = Path(download.value.path()).read_text(encoding="utf-8-sig")
    assert text.splitlines()[0].startswith("technology;source;investment_year;size")
    assert len(text.splitlines()) > 100
    page.wait_for_function(
        "() => document.querySelector('#export-note').textContent.startsWith('CSV')"
    )


def test_added_row_keeps_other_rows(page):
    _choose(page, 0, "test_heat_pump")
    _wait_traces(page, 2)
    page.click("#add-row")
    page.wait_for_function(f"() => document.querySelectorAll('{ROWS}').length === 2")
    # drawing the second row calls the row callback again: the first row stays
    _wait_traces(page, 2)
    first = page.locator(ROWS).nth(0).locator(".etc-dropdown").first
    assert "test_heat_pump" in first.inner_text()
    _choose(page, 1, "test_boiler")
    _wait_traces(page, 3)
    assert "test_heat_pump" in first.inner_text()
    page.locator(ROWS).nth(0).get_by_text("Remove", exact=True).click()
    _wait_traces(page, 1)
    assert page.locator(ROWS).count() == 1
    assert "test_boiler" in page.locator(ROWS).nth(0).inner_text()


def test_typed_probe_and_click(page):
    _choose(page, 0, "test_boiler")
    _wait_traces(page, 1)
    page.click("#details-tab-probe")
    page.fill("#probe-input", "250")
    page.click("#probe-show")  # no wait between typing and the click
    page.wait_for_selector("#probe-table table")
    cells = page.locator("#probe-table tbody tr").first.locator("td").all_inner_texts()
    assert cells[1] == "250"
    # net value: the stored cost of test_boiler includes 19 % tax
    assert float(cells[3].replace(",", "")) == pytest.approx(
        3000 * 250**-0.25 / 1.19, rel=1e-3
    )


def test_fit_adds_function_and_graph_fits_its_box(page):
    page.click("#details-tab-fit")
    assert page.locator("#fit-graph .js-plotly-plot .trace").count() == 0  # control
    page.fill("#fit-points", POINTS)
    page.fill("#fit-name", "My offer")
    page.click("#fit-run")  # no wait between typing and the click
    page.wait_for_function(
        "() => document.querySelector('#fit-note').textContent.includes('My offer')"
    )
    _wait_traces(page, 1)  # the fitted function is selected and plotted
    page.wait_for_function(
        "() => document.querySelectorAll('#fit-graph .js-plotly-plot .trace').length > 0"
    )
    widths = page.evaluate(
        "() => [document.querySelector('#fit-graph .js-plotly-plot .main-svg')"
        ".getBoundingClientRect().width,"
        " document.querySelector('#fit-graph').parentElement.getBoundingClientRect().width]"
    )
    assert widths[0] == pytest.approx(widths[1], abs=4)
    assert widths[0] > 200


def test_reload_restores_defaults(page):
    _choose(page, 0, "test_heat_pump")
    _wait_traces(page, 2)
    page.click("#control-tab-prices")
    page.wait_for_selector("#control-panel-prices:not([hidden])")
    page.click("#quantity-absolute")
    page.wait_for_function(
        "() => document.querySelector('#quantity-absolute').className.includes('pressed')"
    )
    page.reload()
    page.wait_for_selector(ROWS)
    page.wait_for_function("() => document.querySelector('#status').textContent !== ''")
    assert page.is_visible("#control-panel-selection")
    assert not page.is_visible("#control-panel-prices")
    assert "pressed" in page.get_attribute("#quantity-specific", "class")
    assert page.evaluate(TRACES) == 0
    assert page.evaluate("() => document.querySelector('.etc-more').open") is False


def test_price_preview_is_drawn_when_its_tab_opens(page):
    _choose(page, 0, "test_boiler")
    _wait_traces(page, 1)
    page.click("#control-tab-prices")
    page.wait_for_function(
        "() => document.querySelectorAll('#price-graph .js-plotly-plot .trace').length > 0"
    )
    widths = page.evaluate(
        "() => [document.querySelector('#price-graph .js-plotly-plot .main-svg')"
        ".getBoundingClientRect().width,"
        " document.querySelector('#price-graph').parentElement.getBoundingClientRect().width]"
    )
    assert widths[0] == pytest.approx(widths[1], abs=4)
    page.click("#ctl-adjust_prices input")
    page.wait_for_function(
        "() => document.querySelector('#price-note').textContent.includes('Factors to')"
    )


@pytest.mark.parametrize("width", [1280, 1024])
def test_geometry(page, width):
    page.set_viewport_size({"width": width, "height": 800})
    _choose(page, 0, "test_heat_pump")
    _wait_traces(page, 2)
    page.wait_for_function(f"() => ({GEOMETRY})().graphGap <= 20")
    shots = os.environ.get("ETC_SHOTS")

    def check(name: str) -> None:
        found = page.evaluate(GEOMETRY)
        assert found["scrolls"] is False, name
        assert found["heights"] == [32], name
        assert found["wide"] == [], name
        assert found["plotTop"] == 0 and found["paneBottom"] == 0, name
        assert found["paneLeft"] == 0, name
        assert found["unlabelled"] == 0, name
        wanted = ("selection", "prices", "fit") if width == 1280 else ("selection",)
        if shots and name in wanted:
            page.screenshot(path=str(Path(shots) / f"explorer_{width}_{name}.png"))

    check("selection")
    for tab in ("data", "cost", "uncertainty", "prices"):
        page.click(f"#control-tab-{tab}")
        page.wait_for_selector(f"#control-panel-{tab}:not([hidden])")
        check(f"control_{tab}" if tab != "prices" else "prices")
    for tab in ("probe", "plot", "export", "fit"):
        page.click(f"#details-tab-{tab}")
        page.wait_for_selector(f"#details-panel-{tab}:not([hidden])")
        check(f"details_{tab}" if tab != "fit" else "fit")
    # positive control: the same check finds the scroll of a narrow page
    page.set_viewport_size({"width": 600, "height": 800})
    page.wait_for_function(f"() => ({GEOMETRY})().scrolls === true")


def test_calibrate_exports_and_session_roundtrip(page, tmp_path):
    _choose(page, 0, "test_boiler")
    _wait_traces(page, 1)
    page.click("#details-tab-fit")
    page.fill("#fit-points", "100; 800")
    page.click("#calibrate-function")
    page.get_by_role("option").filter(has_text="test_boiler").first.click()
    page.click("#calibrate-run")  # no wait between typing and the click
    page.wait_for_function(
        "() => document.querySelector('#fit-note').textContent.includes('Calibrated')"
    )
    _wait_traces(page, 2)  # the calibrated function is selected and plotted

    page.click("#control-tab-cost")
    page.click("#ctl-include_tax input")
    page.wait_for_function(
        "() => document.querySelector('#plot-note').textContent.includes('gross')"
    )
    page.click("#details-tab-export")
    files = {}
    for button, name in (
        ("#export-xlsx", "cost_functions.xlsx"),
        ("#export-html", "cost_function_explorer.html"),
        ("#export-session", "explorer_session.json"),
    ):
        with page.expect_download() as download:
            page.click(button)
        assert download.value.suggested_filename == name
        files[name] = tmp_path / name
        download.value.save_as(files[name])
    assert files["cost_functions.xlsx"].read_bytes()[:2] == b"PK"
    html = files["cost_function_explorer.html"].read_text(encoding="utf-8")
    assert "calibrated (session)" in html

    page.reload()
    page.wait_for_selector(ROWS)
    assert page.evaluate(TRACES) == 0  # control: the reload emptied the session
    page.click("#details-tab-export")
    page.set_input_files(
        "#session-upload input[type=file]", files["explorer_session.json"]
    )
    page.wait_for_function(
        "() => document.querySelector('#session-note').textContent === 'Session loaded.'"
    )
    _wait_traces(page, 2)
    page.wait_for_function(
        "() => document.querySelector('#plot-note').textContent.includes('gross')"
    )
    # the row "test_boiler, all sources" also matches the calibrated function
    assert page.locator(ROWS).count() == 1
