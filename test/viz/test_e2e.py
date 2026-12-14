"""Browser tests of the explorer app; all numbers are invented.

They need Playwright with Chromium and are skipped without it. Each test
waits on a visible condition, never on a time, and ends with the check that
the browser console shows no error. Set ``ETC_SHOTS`` to a folder to get the
four screenshots of the layout review.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT
"""

import json
import os
import socket
import threading
import time
import urllib.request
from pathlib import Path

import pytest

from energy_technology_catalogs.costs import write_cost_functions
from energy_technology_catalogs.costs.viz.explorer import create_app, state

from .conftest import OEP, SNAPSHOT, fake_load_origin, make_function, two_catalogs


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
    graphFits: Math.abs(holder.width - graph.width) <= 20
      && Math.abs(holder.height - graph.height) <= 20,
    unlabelled: [...document.querySelectorAll('button')].filter(
      b => visible(b) && !b.textContent.trim() && !b.classList.contains('dash-dropdown')).length,
  };
}
"""


@pytest.fixture(scope="module")
def server(module_registry):
    """Explorer with the synthetic registry on a free local port.

    The two catalog origins are dummies (``conftest.two_catalogs``) served
    by a replaced ``state.load_origin``; the real catalog is never loaded.
    """
    patch = pytest.MonkeyPatch()
    patch.setattr(state, "load_origin", fake_load_origin(two_catalogs()))
    yield _serve(module_registry)
    patch.undo()


def _serve(registry) -> str:
    """Start an explorer for a registry on a free local port; its address."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    app = create_app(registry)
    thread = threading.Thread(
        target=lambda: app.run(port=port, debug=False), daemon=True
    )
    thread.start()
    url = f"http://127.0.0.1:{port}/"
    deadline = time.monotonic() + 20
    while True:
        try:
            urllib.request.urlopen(url, timeout=1).close()
            return url
        except OSError:
            if time.monotonic() > deadline:
                raise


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


def _wait_text(page, selector: str, text: str, exact: bool = False) -> None:
    """Wait until the text of an element contains (or equals) ``text``."""
    found = f"document.querySelector({json.dumps(selector)}).textContent"
    test = f"=== {json.dumps(text)}" if exact else f".includes({json.dumps(text)})"
    page.wait_for_function(f"() => {found} {test}".replace(" .includes", ".includes"))


def _origin_box(page, name: str):
    """Checkbox of a catalog origin on the data tab."""
    label = page.locator("#origin-checklist label").filter(
        has_text=state.catalog_label(name)
    )
    return label.locator("input")


def _open(page, group: str, tab: str) -> None:
    page.click(f"#{group}-tab-{tab}")
    page.wait_for_selector(f"#{group}-panel-{tab}:not([hidden])")


def test_select_plot_download(page):
    assert page.evaluate(TRACES) == 0  # control: nothing is plotted at the start
    _choose(page, 0, "test_heat_pump")
    _wait_traces(page, 2)
    assert "2 functions shown" in page.inner_text("#plot-note")
    page.click("#details-tab-export")
    with page.expect_download() as download:
        page.click("#export-csv")
    text = Path(download.value.path()).read_text(encoding="utf-8-sig")
    assert text.splitlines()[0].startswith(
        "origin;technology;source;investment_year;size"
    )
    assert text.splitlines()[1].startswith(f"{state.GIVEN_LABEL};test_heat_pump;")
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

    def check(name: str, shrunk: bool = False) -> None:
        found = page.evaluate(GEOMETRY)
        assert found["scrolls"] is False, name
        assert found["heights"] == [32], name
        # in a pane made smaller than its default a form may reach below the
        # pane: its tab panel scrolls (checked below)
        assert found["wide"] == [] or (shrunk and set(found["wide"]) == {"etc-form"})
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
    # both panes at their limits: largest, then smallest
    for key in ("End", "Home"):
        for name in SPLIT_PANES:
            page.focus(f"#split-{name}")
            page.keyboard.press(key)
        page.wait_for_function(f"() => ({GEOMETRY})().graphFits")
        for tab in ("functions", "plot", "fit"):
            _open(page, "details", tab)
            check(f"limit_{key}_{tab}", shrunk=key == "Home")
    # smallest table pane: the fields of the fit tab scroll to the last control
    reached = page.evaluate(
        "() => { const panel = document.querySelector("
        "'#details-panel-fit .etc-field--scroll');"
        " panel.scrollTop = panel.scrollHeight;"
        " return document.querySelector('#fit-run').getBoundingClientRect().bottom"
        " <= panel.getBoundingClientRect().bottom; }"
    )
    assert reached is True
    # positive control: the same check finds the scroll of a narrow page
    page.set_viewport_size({"width": 600, "height": 800})
    page.wait_for_function(f"() => ({GEOMETRY})().scrolls === true")


SPLIT_PANES = {"controls": "width", "details": "height"}


def _pane_size(page, name: str) -> float:
    return page.evaluate(
        "([pane, side]) => document.querySelector('.etc-pane--' + pane)"
        ".getBoundingClientRect()[side]",
        [name, SPLIT_PANES[name]],
    )


def _wait_pane(page, name: str, size: float, tolerance: float = 2) -> None:
    page.wait_for_function(
        "([pane, side, size, tolerance]) => Math.abs(document.querySelector("
        "'.etc-pane--' + pane).getBoundingClientRect()[side] - size) <= tolerance",
        arg=[name, SPLIT_PANES[name], size, tolerance],
    )


def _drag(page, name: str, dx: float, dy: float) -> None:
    box = page.locator(f"#split-{name}").bounding_box()
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + dx / 2, y + dy / 2)
    page.mouse.move(x + dx, y + dy)
    page.mouse.up()


def test_drag_controls_border(page):
    _choose(page, 0, "test_heat_pump")
    _wait_traces(page, 2)
    assert _pane_size(page, "controls") == pytest.approx(384, abs=1)
    _drag(page, "controls", 100, 0)
    _wait_pane(page, "controls", 484)
    page.wait_for_function(f"() => ({GEOMETRY})().graphFits")
    assert page.evaluate(GEOMETRY)["scrolls"] is False
    assert page.get_attribute("#split-controls", "aria-valuenow") == "484"
    _drag(page, "controls", 2000, 0)
    _wait_pane(page, "controls", 560)  # min(560, 45 % of 1280)
    _drag(page, "controls", -2000, 0)
    _wait_pane(page, "controls", 280)
    page.dblclick("#split-controls")
    _wait_pane(page, "controls", 384)


def test_drag_details_border(page):
    _choose(page, 0, "test_heat_pump")
    _wait_traces(page, 2)
    assert _pane_size(page, "details") == pytest.approx(296, abs=1)
    _drag(page, "details", 0, -100)
    _wait_pane(page, "details", 396)
    page.wait_for_function(f"() => ({GEOMETRY})().graphFits")
    found = page.evaluate(GEOMETRY)
    assert found["scrolls"] is False and found["wide"] == []
    _drag(page, "details", 0, -2000)
    _wait_pane(page, "details", 480)  # min(520, 60 % of 800)
    _drag(page, "details", 0, 2000)
    _wait_pane(page, "details", 160)
    page.dblclick("#split-details")
    _wait_pane(page, "details", 296)


def test_keyboard_resize(page):
    page.focus("#split-controls")
    for _ in range(3):
        page.keyboard.press("ArrowRight")
    _wait_pane(page, "controls", 432)
    page.keyboard.press("ArrowLeft")
    _wait_pane(page, "controls", 416)
    page.keyboard.press("Escape")
    _wait_pane(page, "controls", 384)
    page.focus("#split-details")
    page.keyboard.press("ArrowUp")
    _wait_pane(page, "details", 312)
    page.keyboard.press("End")
    _wait_pane(page, "details", 480)


def test_limits_hold_when_window_shrinks(page):
    _choose(page, 0, "test_heat_pump")
    _wait_traces(page, 2)
    for name in SPLIT_PANES:
        page.focus(f"#split-{name}")
        page.keyboard.press("End")
    _wait_pane(page, "controls", 560)
    _wait_pane(page, "details", 480)
    page.set_viewport_size({"width": 900, "height": 600})
    _wait_pane(page, "controls", 405)  # 45 % of 900
    _wait_pane(page, "details", 360)  # 60 % of 600
    page.wait_for_function(f"() => ({GEOMETRY})().graphFits")
    found = page.evaluate(GEOMETRY)
    assert found["scrolls"] is False and found["wide"] == []
    # the clamped size is kept when the window grows again
    page.set_viewport_size({"width": 1280, "height": 800})
    _wait_pane(page, "controls", 405)


def test_reload_restores_default_sizes(page):
    _drag(page, "controls", 100, 0)
    _wait_pane(page, "controls", 484)
    page.reload()
    page.wait_for_selector(ROWS)
    _wait_pane(page, "controls", 384)
    _wait_pane(page, "details", 296)


def test_handles_are_hidden_on_a_narrow_page(page):
    assert page.is_visible("#split-controls")
    page.set_viewport_size({"width": 700, "height": 800})
    page.wait_for_function(
        "() => !document.querySelector('#split-controls').checkVisibility()"
    )
    assert not page.is_visible("#split-details")


def test_calibrate_exports_and_session_roundtrip(page, tmp_path):
    _open(page, "control", "data")
    _origin_box(page, OEP).click()
    _wait_text(page, "#status", "6 cost functions from 2 origins", exact=True)
    _open(page, "control", "selection")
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
    saved = json.loads(files["explorer_session.json"].read_text(encoding="utf-8"))
    assert saved["version"] == 2 and saved["origins"] == [OEP]
    assert [entry["origin"] for entry in saved["functions"]] == ["session"]

    page.reload()
    page.wait_for_selector(ROWS)
    _wait_text(page, "#status", "3 cost functions from 1 origin", exact=True)
    assert page.evaluate(TRACES) == 0  # control: the reload emptied the session
    _open(page, "control", "data")
    assert not _origin_box(page, OEP).is_checked()  # control: unticked again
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
    # the ticked origin and the calibrated function are back
    _wait_text(page, "#status", "7 cost functions from 3 origins", exact=True)
    assert _origin_box(page, OEP).is_checked()
    # the row "test_boiler, all sources" also matches the calibrated function
    assert page.locator(ROWS).count() == 1


def _trace_names(page) -> list[str]:
    return page.evaluate(
        "() => document.querySelector('#main-graph .js-plotly-plot').data"
        ".filter(t => t.meta && t.meta.role === 'curve').map(t => t.name)"
    )


def test_compare_two_origins(page):
    _open(page, "control", "data")
    _origin_box(page, OEP).click()
    _wait_text(page, "#status", "6 cost functions from 2 origins", exact=True)
    # with one catalog origin there is nothing to compare
    assert page.inner_text("#comparison-note") == ""
    _origin_box(page, SNAPSHOT).click()
    _wait_text(page, "#comparison-note", "1 equal, 1 different")
    assert page.inner_text("#status") == "8 cost functions from 3 origins"

    _open(page, "control", "selection")
    _choose(page, 0, "test_store")
    _wait_traces(page, 2)
    row = page.locator(ROWS).nth(0)
    assert "All origins" in row.locator(".etc-dropdown").nth(1).inner_text()
    names = _trace_names(page)
    assert names[0].endswith("(OEP)") and names[1].endswith("(snapshot)")

    _open(page, "control", "data")
    _origin_box(page, SNAPSHOT).click()
    _wait_traces(page, 1)
    _wait_text(page, "#comparison-note", "", exact=True)
    # the row is unchanged: it now selects the function of the one origin
    assert "test_store" in row.locator(".etc-dropdown").first.inner_text()
    assert page.locator(ROWS).count() == 1
    assert not _trace_names(page)[0].endswith("(snapshot)")


def test_upload_is_listed_as_origin_and_removable(page, tmp_path):
    path = tmp_path / "offer.json"
    write_cost_functions(
        [make_function(technology="test_offer", source="offer X")], path
    )
    _open(page, "control", "data")
    page.wait_for_selector("#origin-table table")
    listed = page.inner_text("#origin-table")
    assert state.GIVEN_LABEL in listed and "offer.json" not in listed  # control
    page.set_input_files("#upload-functions input[type=file]", str(path))
    _wait_text(page, "#origin-table", "offer.json")
    assert "Listed as origin 'offer.json'" in page.inner_text("#data-note")
    _wait_text(page, "#status", "4 cost functions from 2 origins", exact=True)

    _open(page, "control", "selection")
    _choose(page, 0, "test_offer")
    _wait_traces(page, 1)

    _open(page, "control", "data")
    offer = page.locator("#origin-table tr").filter(has_text="offer.json")
    offer.get_by_text("Remove", exact=True).click()
    _wait_traces(page, 0)
    _wait_text(page, "#data-note", "Removed 'offer.json' with 1 cost functions.")
    _wait_text(page, "#status", "3 cost functions from 1 origin", exact=True)
    assert "offer.json" not in page.inner_text("#origin-table")
    assert page.locator(ROWS).count() == 1


COLLISIONS = """
() => {
  const graph = document.querySelector('#main-graph .js-plotly-plot');
  const box = (e) => e.getBoundingClientRect();
  const overlap = (a, b) => a.left < b.right - 1 && b.left < a.right - 1
    && a.top < b.bottom - 1 && b.top < a.bottom - 1;
  const pairs = (selector) => {
    const boxes = [...graph.querySelectorAll(selector)].map(box).filter(b => b.width > 0);
    let found = 0;
    for (let i = 0; i < boxes.length; i++) {
      for (let j = i + 1; j < boxes.length; j++) {
        if (overlap(boxes[i], boxes[j])) { found += 1; }
      }
    }
    return found;
  };
  const whole = box(graph);
  const inside = (b) => b.left >= whole.left - 1 && b.right <= whole.right + 1
    && b.top >= whole.top - 1 && b.bottom <= whole.bottom + 1;
  const titles = [...graph.querySelectorAll('.g-xtitle text, .annotation-text')].map(box);
  const area = box(graph.querySelector('.nsewdrag'));
  const legend = graph.querySelector('.legend .bg');
  const xTitle = graph.querySelector('.g-xtitle text');
  return {
    xTicks: pairs('.xtick text'),
    yTicks: pairs('.ytick text'),
    nTitles: titles.length,
    titlesInside: titles.every(inside),
    plotShare: area.height / whole.height,
    legendOnTitle: Boolean(legend && xTitle && overlap(box(legend), box(xTitle))),
    wideChrome: [...document.querySelectorAll('.etc-header *, .etc-footer')]
      .filter(e => box(e).right > window.innerWidth + 1).length,
    scrolls: document.documentElement.scrollWidth > window.innerWidth
      || document.documentElement.scrollHeight > window.innerHeight,
  };
}
"""
N_MANY = 20


@pytest.fixture(scope="module")
def many_server():
    """Explorer with one function and with a technology of 20 functions."""
    from energy_technology_catalogs.costs import CostFunctionRegistry, PowerLaw

    from .conftest import make_function

    registry = CostFunctionRegistry()
    registry.add(make_function(technology="test_single", tax_rate=0.19))
    for number in range(N_MANY):
        registry.add(
            make_function(
                technology="test_many_district_heating_heat_pumps",
                source=f"synthetic study number {number + 1:02d} of a long series",
                form=PowerLaw(0.0, 2500.0 + 150.0 * number, -0.2),
            )
        )
    return _serve(registry)


@pytest.mark.parametrize("size", [(1280, 800), (1024, 800), (900, 600)])
@pytest.mark.parametrize("technology", ["test_single", "test_many"])
def test_no_collisions(browser, many_server, size, technology):
    """Review Focus 5: labels, titles and legend keep apart at any size."""
    page = browser.new_page(viewport={"width": size[0], "height": size[1]})
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(many_server)
    page.wait_for_selector(ROWS)
    _choose(page, 0, technology)
    count = 1 if technology == "test_single" else N_MANY
    _wait_traces(page, count)
    page.wait_for_function(f"() => ({GEOMETRY})().graphFits")
    shots = os.environ.get("ETC_SHOTS")

    def check(name: str) -> None:
        page.wait_for_function(f"() => ({COLLISIONS})().nTitles === 2")
        found = page.evaluate(COLLISIONS)
        if shots and (size == (900, 600) or name == "plain"):
            file = f"collisions_{size[0]}_{count}_{name}.png"
            page.screenshot(path=str(Path(shots) / file))
        assert found["xTicks"] == 0 and found["yTicks"] == 0, (name, found)
        assert found["titlesInside"] is True, (name, found)
        # a window of 600 px leaves the graph about 270 px: less is possible
        assert found["plotShare"] >= (0.4 if size[1] >= 800 else 0.3), (name, found)
        assert found["legendOnTitle"] is False, (name, found)
        assert found["wideChrome"] == 0 and found["scrolls"] is False, (name, found)

    check("plain")
    page.click("#details-tab-plot")
    page.click("#ctl-minor_grid input")
    page.wait_for_function(
        "() => document.querySelector('#main-graph .js-plotly-plot')"
        ".layout.xaxis.minor?.showgrid === true"
    )
    check("minor_grid")
    # zoom into half a decade of the size axis
    page.evaluate(
        "() => Plotly.relayout(document.querySelector('#main-graph .js-plotly-plot'),"
        " {'xaxis.range': [2, 2.5]})"
    )
    check("zoomed")
    # positive control: the check finds labels forced onto each other
    page.evaluate(
        "() => Plotly.relayout(document.querySelector('#main-graph .js-plotly-plot'),"
        " {'xaxis.autorange': true, 'xaxis.nticks': 200, 'xaxis.tickangle': 0,"
        " 'xaxis.tickformat': '.6f'})"
    )
    page.wait_for_function(f"() => ({COLLISIONS})().xTicks > 0")
    assert errors == []
    page.close()


def test_empty_plot_shows_only_the_message(page):
    hidden = page.evaluate(
        "() => { const l = document.querySelector('#main-graph .js-plotly-plot').layout;"
        " return [l.xaxis.visible, l.yaxis.visible, l.annotations.length]; }"
    )
    assert hidden == [False, False, 1]
    if os.environ.get("ETC_SHOTS"):
        page.screenshot(path=str(Path(os.environ["ETC_SHOTS"]) / "empty_state.png"))
