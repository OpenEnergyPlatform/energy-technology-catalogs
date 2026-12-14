"""Static HTML explorer of cost functions.

One HTML file that shows cost functions without a Python server: the curves
are calculated here once, embedded as JSON, and the page recomputes the
shown quantity in JavaScript when the user changes a control. The file can
be opened from disk, attached to a report or put on a documentation site.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT

Method: each function is evaluated on its own size range only (no
extrapolation) at the prices of its own price year, including value-added
tax, once with and once without planning and installation. The page then
applies, in this order, the tax division, the price factor
``level[target] / level[price_year]`` of the embedded price index, the
product with the size for the absolute cost and the uncertainty multipliers.
Uncertainty bands are embedded only where they are a size-independent
multiple of the cost (relative output modes, see ``quantile_multipliers``).
The probe table interpolates linearly in the logarithm of the size between
the embedded sizes and says so.
"""

from __future__ import annotations

import base64
import datetime
import hashlib
import html
import json
import logging
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from importlib.resources import files
from pathlib import Path
from typing import Any

from energy_technology_catalogs.costs.core import CostFunction
from energy_technology_catalogs.costs.inflation import PriceIndex
from energy_technology_catalogs.costs.viz.colors import style_sequence
from energy_technology_catalogs.costs.viz.curves import (
    CurveSettings,
    _uncertain,
    compute_curves,
    quantile_multipliers,
)
from energy_technology_catalogs.costs.viz.figures import (
    currency_label,
    price_index_levels,
)


logger = logging.getLogger(__name__)

_ASSETS = "assets"
_JSON_ESCAPES = {"<": "\\u003c", ">": "\\u003e", "&": "\\u0026"}
_MARKER = re.compile(r"@@[A-Z]+@@")

_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>@@TITLE@@</title>
<style>
@@CSS@@
</style>
@@PLOTLY@@
</head>
<body>
<div class="etc-app etc-static">
  <header class="etc-header">
    <h1 class="etc-title">@@TITLE@@</h1>
    <span class="etc-subtitle">energy-technology-catalogs</span>
    <span class="etc-status" id="etc-status">@@STATUS@@</span>
  </header>
  <section class="etc-pane etc-pane--controls" aria-label="Selection and settings">
    <div class="etc-pane-body">
      <div class="etc-form">
        <label class="etc-field etc-field--12" id="etc-origin-field" hidden>
          <span class="etc-label">Data origin</span>
          <select class="etc-select" id="etc-origin"></select>
        </label>
        <label class="etc-field etc-field--12">
          <span class="etc-label">Technology type</span>
          <select class="etc-select" id="etc-type"></select>
        </label>
        <label class="etc-field etc-field--12">
          <span class="etc-label">Technology</span>
          <select class="etc-select" id="etc-technology"></select>
        </label>
        <label class="etc-field etc-field--8">
          <span class="etc-label">Source</span>
          <select class="etc-select" id="etc-source"></select>
        </label>
        <label class="etc-field etc-field--4">
          <span class="etc-label">Investment year</span>
          <select class="etc-select" id="etc-year"></select>
        </label>
        <label class="etc-field etc-field--4">
          <span class="etc-label">Size unit</span>
          <select class="etc-select" id="etc-unit"></select>
        </label>
        <label class="etc-field etc-field--8">
          <span class="etc-label">Price year</span>
          <select class="etc-select" id="etc-target"></select>
        </label>
        <label class="etc-field etc-field--12">
          <span class="etc-label" id="etc-probe-label">Probe size</span>
          <input class="etc-input" id="etc-probe" type="number" min="0" step="any">
        </label>
        <label class="etc-check">
          <input type="checkbox" id="etc-installation">
          <span>With installation</span>
        </label>
        <label class="etc-check">
          <input type="checkbox" id="etc-tax">
          <span>Include VAT</span>
        </label>
        <label class="etc-check">
          <input type="checkbox" id="etc-band">
          <span>Uncertainty band</span>
        </label>
        <label class="etc-check">
          <input type="checkbox" id="etc-log-x">
          <span>Log size axis</span>
        </label>
        <label class="etc-check">
          <input type="checkbox" id="etc-log-y">
          <span>Log cost axis</span>
        </label>
        <label class="etc-check">
          <input type="checkbox" id="etc-minor-grid">
          <span>Minor gridlines</span>
        </label>
      </div>
      <button type="button" class="etc-button" id="etc-reset">Reset selection</button>
      @@WORKBOOK@@
      <p class="etc-note" id="etc-notes" aria-live="polite"></p>
    </div>
  </section>
  <section class="etc-pane etc-pane--plot" aria-label="Plot">
    <div class="etc-plot-bar">
      <div class="etc-segments" role="group" aria-label="Quantity">
        <button type="button" class="etc-button" data-quantity="specific">Specific</button>
        <button type="button" class="etc-button" data-quantity="absolute">Absolute</button>
        <button type="button" class="etc-button" data-quantity="fixed_om">Fixed O&amp;M</button>
      </div>
      <span class="etc-note" id="etc-count"></span>
    </div>
    <div class="etc-plot" id="etc-plot"></div>
  </section>
  <section class="etc-pane etc-pane--details" aria-label="Values at the probe size">
    <div class="etc-scroll">
      <table class="etc-table" id="etc-probe-table">
        <thead>
          <tr>
            <th>Function</th>
            <th class="etc-number">Size</th>
            <th class="etc-number">Specific investment cost</th>
            <th class="etc-number">Investment cost</th>
            <th class="etc-number">Fixed O&amp;M cost</th>
            <th>Note</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </section>
  <footer class="etc-footer">@@FOOTER@@</footer>
</div>
<script type="application/json" id="etc-data">@@DATA@@</script>
<script>
@@JS@@
</script>
</body>
</html>
"""


def _asset(name: str) -> str:
    """Text of a file in the assets folder of this package."""
    return (
        files("energy_technology_catalogs.costs.viz")
        .joinpath(_ASSETS)
        .joinpath(name)
        .read_text(encoding="utf-8")
    )


def _numbers(values: Iterable[float]) -> list[float | None]:
    """Floats for JSON; NaN and infinite values become null."""
    return [float(value) if math.isfinite(value) else None for value in values]


def _band(function: CostFunction, settings: CurveSettings) -> list[float] | None:
    """Lower and upper multiplier of the band, or None.

    The multipliers are embedded also with ``show_uncertainty=False``: that
    setting is only the initial state of the band control of the page.
    """
    uncertain = _uncertain(function, settings)
    if uncertain is None:
        return None
    flags = replace(settings, include_tax=True, include_installation=True)
    multipliers = quantile_multipliers(uncertain, settings.quantiles, flags)
    if multipliers is None:
        logger.info(
            "No band for '%s' in the static page: it depends on the size.",
            function.name,
        )
        return None
    return [float(multipliers[level]) for level in settings.quantiles]


def _record(
    position: int,
    function: CostFunction,
    style: Mapping[str, str],
    settings: CurveSettings,
    origin: str = "",
    show_origin: bool = False,
) -> dict[str, Any]:
    """Payload entry of one function."""
    own = replace(
        settings,
        size_min=None,
        size_max=None,
        extrapolate=False,
        target_year=None,
        include_tax=True,
        show_uncertainty=False,
        size_unit=function.size_unit,
    )
    (with_installation,), _ = compute_curves(
        [function], replace(own, include_installation=True)
    )
    (without_installation,), _ = compute_curves(
        [function], replace(own, include_installation=False)
    )
    fixed_om = with_installation.fixed_om_specific
    support = with_installation.support_sizes
    return {
        "id": f"f{position}",
        "technology": function.technology,
        "source": function.source,
        "investment_year": function.investment_year,
        "label": f"{function.key} [{origin}]" if show_origin else str(function.key),
        "origin": origin,
        "origin_label": origin or "(none)",
        "technology_type": function.technology_type.name,
        "technology_type_label": function.technology_type.label(),
        "size_unit": function.size_unit,
        "currency": currency_label(function.currency),
        "price_year": function.price_year,
        "tax_rate": float(function.tax_rate),
        "color": style["color"],
        "dash": style["dash"],
        "sizes": _numbers(with_installation.sizes),
        "specific_with_installation": _numbers(with_installation.specific),
        "specific_without_installation": _numbers(without_installation.specific),
        "band": _band(function, settings),
        "fixed_om_specific": None if fixed_om is None else _numbers(fixed_om),
        "support_sizes": [] if support is None else _numbers(support),
    }


def _levels(
    functions: list[CostFunction], index: PriceIndex, target_year: int | None
) -> dict[str, float]:
    """Price level by year from the first price year to the last index year."""
    years = [f.price_year for f in functions if f.price_year is not None]
    if target_year is not None:
        years.append(target_year)
    if not years:
        return {}
    start = min(years)
    end = max([*years, *index.rates])
    return {
        str(year): level
        for year, level in price_index_levels(index, start, start, end).items()
    }


def static_payload(
    functions: Iterable[CostFunction],
    settings: CurveSettings | None = None,
    *,
    price_index: PriceIndex | None = None,
    attribution: Mapping[str, str] | None = None,
    origins: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Data of the static explorer page.

    :param functions: Cost functions in display order; any size units.
    :param settings: Point count, uncertainty settings and the initial
        state of the controls (installation, tax, target year, bands);
        size limits, extrapolation and the size unit are ignored, each
        function is shown on its own size range.
    :param price_index: Price index of the price year control; None uses
        ``settings.price_index`` or ``PriceIndex.default()``.
    :param attribution: ``title``, ``license``, ``attribution`` and ``url``
        of the data, shown in the footer; None shows none.
    :param origins: Display text of the data origin of each function, in
        the order of ``functions``. With more than one distinct origin the
        page offers a filter by origin and the labels name the origin, so
        that functions with the same key can be compared.
    :return: JSON-compatible dict with ``functions`` (one entry per
        function with identity, ``label``, ``origin``, ``currency`` symbol,
        ``price_year``, ``tax_rate``, style, ``sizes``, the specific cost
        including tax with and without installation in currency per size
        unit at prices of the price year, ``band`` multipliers or None,
        ``fixed_om_specific`` in currency per size unit and year or None,
        ``support_sizes``), ``price_index`` (level by year as text,
        100 in the first year), ``defaults`` (initial control state),
        ``quantiles``, ``attribution`` and ``generated`` (ISO date).
    :raises ValueError: If ``origins`` has another length than ``functions``.
    """
    settings = settings or CurveSettings()
    functions = list(functions)
    if origins is not None and len(origins) != len(functions):
        raise ValueError(
            f"origins needs one entry per function: got {len(origins)} for "
            f"{len(functions)} functions."
        )
    names = [""] * len(functions) if origins is None else [str(o) for o in origins]
    several = len(set(names)) > 1
    if several and "" in names:
        raise ValueError(
            "origins must not hold an empty text next to other origins: the "
            "page could not filter by it."
        )
    index = price_index or settings.price_index or PriceIndex.default()
    styles = style_sequence(functions)
    return {
        "functions": [
            _record(position, function, style, settings, name, several)
            for position, (function, style, name) in enumerate(
                zip(functions, styles, names)
            )
        ],
        "price_index": _levels(functions, index, settings.target_year),
        "defaults": {
            "quantity": "specific",
            "include_installation": settings.include_installation,
            "include_tax": settings.include_tax,
            "target_year": settings.target_year,
            "show_uncertainty": settings.show_uncertainty,
            "log_x": True,
            "log_y": False,
            "minor_grid": False,
        },
        "quantiles": [float(level) for level in settings.quantiles],
        "attribution": None if attribution is None else dict(attribution),
        "generated": datetime.date.today().isoformat(),
    }


def _plotly_script(include_plotlyjs: bool | str) -> str:
    """Script element that loads plotly.js."""
    from plotly.offline import get_plotlyjs, get_plotlyjs_version

    if include_plotlyjs is True:
        return f"<script>{get_plotlyjs()}</script>"
    if include_plotlyjs is False:
        return ""
    if include_plotlyjs == "cdn":
        digest = hashlib.sha256(get_plotlyjs().encode("utf-8")).digest()
        integrity = "sha256-" + base64.b64encode(digest).decode("ascii")
        url = f"https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js"
        return (
            f'<script charset="utf-8" src="{url}" '
            f'integrity="{integrity}" crossorigin="anonymous"></script>'
        )
    raise ValueError(
        f"include_plotlyjs must be True, False or 'cdn', got {include_plotlyjs!r}."
    )


def _footer(attribution: Mapping[str, str] | None) -> str:
    """HTML of the footer line."""
    made = "Made with energy-technology-catalogs."
    if not attribution:
        return html.escape(made)
    text = attribution.get("attribution") or attribution.get("title") or ""
    parts = [html.escape(text)]
    if attribution.get("license"):
        parts.append(f"License: {html.escape(attribution['license'])}.")
    if attribution.get("url"):
        href = html.escape(attribution["url"], quote=True)
        parts.append(f'<a href="{href}">Data table</a>.')
    parts.append(html.escape(made))
    return " ".join(parts)


def _json_for_html(payload: Mapping[str, Any]) -> str:
    """JSON text that cannot end its script element or start markup."""
    text = json.dumps(payload, allow_nan=False, ensure_ascii=False)
    for char, escaped in _JSON_ESCAPES.items():
        text = text.replace(char, escaped)
    return text


def write_static_explorer(
    functions: Iterable[CostFunction],
    path: str | Path,
    *,
    settings: CurveSettings | None = None,
    title: str = "Cost function explorer",
    include_plotlyjs: bool | str = True,
    workbook_href: str | None = None,
    attribution: Mapping[str, str] | None = None,
    price_index: PriceIndex | None = None,
    origins: Sequence[str] | None = None,
) -> Path:
    """Write the static explorer of cost functions to an HTML file.

    :param functions: Cost functions in display order.
    :param path: Output file; its folder must exist.
    :param settings: See :func:`static_payload`.
    :param title: Page title and header text.
    :param include_plotlyjs: True embeds plotly.js (about 5 MB, works
        offline), ``"cdn"`` loads it from the plotly CDN, False leaves it
        out for pages that load plotly.js themselves.
    :param workbook_href: Link target of an Excel workbook with the same
        functions, e.g. a relative file name; None shows no link.
    :param attribution: ``title``, ``license``, ``attribution`` and ``url``
        of the data, shown in the footer, e.g. from
        ``sources.catalog_attribution``; None shows none.
    :param price_index: See :func:`static_payload`.
    :param origins: See :func:`static_payload`.
    :return: The path of the written file.
    :raises ValueError: For another ``include_plotlyjs`` value or
        ``origins`` of another length than ``functions``.
    """
    plotly = _plotly_script(include_plotlyjs)
    payload = static_payload(
        functions,
        settings,
        price_index=price_index,
        attribution=attribution,
        origins=origins,
    )
    count = len(payload["functions"])
    status = (
        f"{count} cost function{'' if count == 1 else 's'}, "
        f"generated {payload['generated']}"
    )
    workbook = ""
    if workbook_href:
        href = html.escape(workbook_href, quote=True)
        workbook = (
            f'<a class="etc-button etc-button--link" href="{href}" download>'
            "Download the workbook</a>"
        )
    replacements = {
        "@@TITLE@@": html.escape(title),
        "@@CSS@@": _asset("static_explorer.css"),
        "@@PLOTLY@@": plotly,
        "@@STATUS@@": html.escape(status),
        "@@WORKBOOK@@": workbook,
        "@@FOOTER@@": _footer(attribution),
        "@@DATA@@": _json_for_html(payload),
        "@@JS@@": _asset("static_explorer.js"),
    }
    # one pass: markers inside the inserted texts are left alone
    text = _MARKER.sub(lambda match: replacements[match.group(0)], _PAGE)
    path = Path(path)
    path.write_text(text, encoding="utf-8")
    logger.info("Static explorer with %d functions written to %s.", count, path)
    return path
