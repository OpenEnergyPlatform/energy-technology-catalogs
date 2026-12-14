/*
SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT

Static cost function explorer: reads the payload written by
energy_technology_catalogs.costs.viz.static and redraws the plot and the
probe table when a control changes. Plain ES2017, no framework, no network.

Per function the payload holds the specific cost including value-added tax
at prices of the function's own price year on its own size range. This
script applies, in this order: choice of installation, tax division,
price factor level[target] / level[price_year], product with the size for
the absolute cost, uncertainty multipliers. Text from the data is passed
to the DOM with textContent and to plotly.js with HTML entities escaped.
*/
(function () {
  "use strict";

  const DATA = JSON.parse(document.getElementById("etc-data").textContent);
  const FUNCTIONS = DATA.functions;
  const LEVELS = DATA.price_index;
  const ALL = "";
  const MAX_PLOTTED = 20;
  const BAND_OPACITY = 0.18;
  const TITLE_LINE_CHARS = 60;    // as figures.TITLE_LINE_CHARS
  const LEGEND_LABEL_CHARS = 60;  // as figures.LEGEND_LABEL_CHARS
  const LOG_TICKS = 5;            // as figures.LOG_TICKS
  const FONT =
    'system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", ' +
    '"Noto Sans", "Liberation Sans", Arial, sans-serif';
  const NUMBER = new Intl.NumberFormat("en-US", { maximumSignificantDigits: 4 });

  const defaults = DATA.defaults;
  const state = {
    origin: ALL,
    type: ALL,
    technology: ALL,
    source: ALL,
    year: ALL,
    unit: null,
    quantity: defaults.quantity,
    installation: defaults.include_installation,
    tax: defaults.include_tax,
    band: defaults.show_uncertainty,
    logX: defaults.log_x,
    logY: defaults.log_y,
    minorGrid: Boolean(defaults.minor_grid),
    target: defaults.target_year === null ? ALL : String(defaults.target_year),
    probe: null,
    probeEdited: false,
  };

  function el(id) {
    return document.getElementById(id);
  }

  /* ------------------------------------------------------------ helpers */

  function escapeMarkup(text) {
    return String(text)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  function unique(values) {
    return Array.from(new Set(values));
  }

  function common(values) {
    const distinct = unique(values);
    return distinct.length === 1 ? distinct[0] : null;
  }

  function mostFrequent(values) {
    const counts = new Map();
    values.forEach(function (value) {
      counts.set(value, (counts.get(value) || 0) + 1);
    });
    let best = null;
    counts.forEach(function (count, value) {
      if (best === null || count > counts.get(best)) {
        best = value;
      }
    });
    return best;
  }

  function rgba(hex, alpha) {
    const value = parseInt(hex.slice(1), 16);
    return (
      "rgba(" + (value >> 16) + "," + ((value >> 8) & 255) + "," +
      (value & 255) + "," + alpha + ")"
    );
  }

  function format(value) {
    return NUMBER.format(value);
  }

  /* ----------------------------------------------------------- selection */

  function matches(fn, upTo) {
    const checks = [
      ["origin", fn.origin],
      ["type", fn.technology_type],
      ["technology", fn.technology],
      ["source", fn.source],
      ["year", String(fn.investment_year)],
    ];
    return checks.slice(0, upTo).every(function (check) {
      return state[check[0]] === ALL || state[check[0]] === check[1];
    });
  }

  function fillSelect(select, options, current) {
    select.replaceChildren();
    options.forEach(function (option) {
      const node = document.createElement("option");
      node.value = option.value;
      node.textContent = option.text;
      select.appendChild(node);
    });
    const values = options.map(function (option) {
      return option.value;
    });
    const chosen = values.indexOf(current) >= 0 ? current : values[0];
    select.value = chosen;
    return chosen;
  }

  function filterOptions(field, allText, upTo, value, text) {
    const pool = FUNCTIONS.filter(function (fn) {
      return matches(fn, upTo);
    });
    const seen = new Map();
    pool.forEach(function (fn) {
      seen.set(value(fn), text(fn));
    });
    const options = Array.from(seen, function (entry) {
      return { value: entry[0], text: entry[1] };
    }).sort(function (a, b) {
      return a.text.localeCompare(b.text);
    });
    const select = el("etc-" + field);
    state[field] = fillSelect(
      select, [{ value: ALL, text: allText }].concat(options), state[field]
    );
  }

  function updateFilters() {
    filterOptions("origin", "All origins", 0,
      function (fn) { return fn.origin; },
      function (fn) { return fn.origin_label; });
    filterOptions("type", "All technology types", 1,
      function (fn) { return fn.technology_type; },
      function (fn) { return fn.technology_type_label; });
    filterOptions("technology", "All technologies", 2,
      function (fn) { return fn.technology; },
      function (fn) { return fn.technology; });
    filterOptions("source", "All sources", 3,
      function (fn) { return fn.source; },
      function (fn) { return fn.source; });
    filterOptions("year", "All years", 4,
      function (fn) { return String(fn.investment_year); },
      function (fn) { return String(fn.investment_year); });
    const matching = FUNCTIONS.filter(function (fn) {
      return matches(fn, 5);
    });
    const units = matching.map(function (fn) { return fn.size_unit; });
    const current = units.indexOf(state.unit) >= 0 ? state.unit : mostFrequent(units);
    const options = unique(units).map(function (unit) {
      return { value: unit, text: unit };
    });
    state.unit = options.length ? fillSelect(el("etc-unit"), options, current) : null;
    if (!options.length) {
      el("etc-unit").replaceChildren();
    }
    return matching;
  }

  /* -------------------------------------------------------------- values */

  function priceFactor(fn) {
    if (state.target === ALL || fn.price_year === null) {
      return 1;
    }
    const to = LEVELS[state.target];
    const from = LEVELS[String(fn.price_year)];
    return to && from ? to / from : 1;
  }

  function priceYear(fn) {
    return state.target === ALL ? fn.price_year : Number(state.target);
  }

  /* Values of the active quantity at the embedded sizes, or null. */
  function values(fn) {
    const factor = priceFactor(fn);
    if (state.quantity === "fixed_om") {
      if (fn.fixed_om_specific === null) {
        return null;
      }
      return fn.fixed_om_specific.map(function (v) {
        return v === null ? null : v * factor;
      });
    }
    const gross = state.installation
      ? fn.specific_with_installation
      : fn.specific_without_installation;
    const tax = state.tax ? 1 : 1 / (1 + fn.tax_rate);
    return gross.map(function (v, i) {
      if (v === null) {
        return null;
      }
      const specific = v * tax * factor;
      return state.quantity === "absolute" ? specific * fn.sizes[i] : specific;
    });
  }

  function band(fn, ys) {
    if (!state.band || fn.band === null || state.quantity === "fixed_om") {
      return null;
    }
    return fn.band.map(function (multiplier) {
      return ys.map(function (v) {
        return v === null ? null : v * multiplier;
      });
    });
  }

  /* Value at a size by linear interpolation in log size, or null. */
  function interpolate(sizes, ys, size) {
    const last = sizes.length - 1;
    if (!(size >= sizes[0] && size <= sizes[last])) {
      return null;
    }
    for (let i = 0; i < last; i += 1) {
      if (size <= sizes[i + 1]) {
        const a = ys[i];
        const b = ys[i + 1];
        if (a === null || b === null) {
          return null;
        }
        const t =
          (Math.log(size) - Math.log(sizes[i])) /
          (Math.log(sizes[i + 1]) - Math.log(sizes[i]));
        return a + t * (b - a);
      }
    }
    return ys[last];
  }

  /* ---------------------------------------------------------------- plot */

  function costUnit(currency, unit) {
    if (state.quantity === "fixed_om") {
      return currency + "/(" + unit + "·a)";
    }
    return state.quantity === "specific" ? currency + "/" + unit : currency;
  }

  /* Text broken into lines of at most TITLE_LINE_CHARS characters. */
  function wrap(text) {
    const lines = [];
    let line = "";
    text.split(" ").forEach(function (word) {
      if (line && (line + " " + word).length > TITLE_LINE_CHARS) {
        lines.push(line);
        line = word;
      } else {
        line = line ? line + " " + word : word;
      }
    });
    lines.push(line);
    return lines.join("\n");
  }

  /* Legend label of at most LEGEND_LABEL_CHARS characters; the middle is
     left out, as labels often differ only at their end. */
  function shortLabel(label) {
    if (label.length <= LEGEND_LABEL_CHARS) {
      return label;
    }
    const tail = Math.floor(LEGEND_LABEL_CHARS / 3);
    const head = LEGEND_LABEL_CHARS - tail - 1;
    return label.slice(0, head) + "\u2026" + label.slice(label.length - tail);
  }

  /* Titles of the size and the cost axis; the cost title has the quantity
     and unit on its first line and the notes on the following ones,
     separated by newlines. */
  function axisTitles(shown) {
    const unit = state.unit || "size unit";
    const currency = common(shown.map(function (fn) { return fn.currency; })) || "currency";
    const year = common(shown.map(priceYear));
    const prices = year !== null ? year + " prices" : "price year of each function";
    const x = "Size in " + unit;
    if (state.quantity === "fixed_om") {
      return [x, "Fixed O&M cost in " + costUnit(currency, unit) + "\n" +
        wrap("(" + prices + ")")];
    }
    /* A function without a tax rate stays net when tax is switched on. */
    const taxed = shown.filter(function (fn) { return fn.tax_rate > 0; }).length;
    const tax = !state.tax || taxed === 0
      ? "net"
      : (taxed === shown.length ? "incl. VAT" : "incl. VAT where a rate is stored");
    const notes = [
      tax,
      state.installation ? "with installation" : "without installation",
      prices,
    ];
    const name = state.quantity === "specific"
      ? "Specific investment cost" : "Investment cost";
    return [x, name + " in " + costUnit(currency, unit) + "\n" +
      wrap("(" + notes.join(", ") + ")")];
  }

  function traces(fn, ys) {
    const name = escapeMarkup(shortLabel(fn.label));
    const result = [];
    const hover =
      escapeMarkup(fn.label) + "<br>%{x:.4g} " + escapeMarkup(fn.size_unit) +
      ": %{y:,.4g} " + escapeMarkup(costUnit(fn.currency, fn.size_unit)) +
      "<extra></extra>";
    const bounds = band(fn, ys);
    if (bounds !== null) {
      result.push({
        x: fn.sizes, y: bounds[0], mode: "lines", line: { width: 0 },
        legendgroup: fn.id, showlegend: false, hoverinfo: "skip",
        meta: { role: "band_low", id: fn.id },
      });
      result.push({
        x: fn.sizes, y: bounds[1], mode: "lines", line: { width: 0 },
        fill: "tonexty", fillcolor: rgba(fn.color, BAND_OPACITY),
        legendgroup: fn.id, showlegend: false, hoverinfo: "skip",
        meta: { role: "band_high", id: fn.id },
      });
    }
    result.push({
      x: fn.sizes, y: ys, mode: "lines", name: name,
      line: { color: fn.color, dash: fn.dash, width: 2 },
      legendgroup: fn.id, hovertemplate: hover,
      meta: { role: "curve", id: fn.id },
    });
    if (fn.support_sizes.length && state.quantity !== "fixed_om") {
      result.push({
        x: fn.support_sizes,
        y: fn.support_sizes.map(function (s) { return interpolate(fn.sizes, ys, s); }),
        mode: "markers", legendgroup: fn.id, showlegend: false,
        marker: { color: fn.color, size: 8, line: { color: "white", width: 2 } },
        hovertemplate: hover.replace("<extra>", "<br>support point<extra>"),
        meta: { role: "support", id: fn.id },
      });
    }
    return result;
  }

  function layout(shown, empty) {
    const titles = axisTitles(shown);
    /* as figures.AXIS_FRAME: a line on all four sides of the plot area,
       short tick marks and at most about eight labelled ticks */
    const grid = {
      gridcolor: "#e9f0f5", zeroline: false, showline: true, mirror: true,
      linecolor: "#d7e2ea", linewidth: 1, ticks: "outside", ticklen: 4,
      tickcolor: "#d7e2ea", visible: !empty,
    };
    if (state.minorGrid) {
      grid.minor = { showgrid: true, gridcolor: "#f1f5f8" };
    }
    const result = {
      font: { family: FONT, size: 13, color: "#294456" },
      paper_bgcolor: "#ffffff",
      plot_bgcolor: "#ffffff",
      margin: { l: 60, r: 20, t: 12, b: 60 },
      hovermode: "closest",
      showlegend: true,
      // legend at the bottom of the figure, below the size axis title
      legend: {
        orientation: "h", x: 0, xanchor: "left",
        y: 0, yanchor: "bottom", yref: "container", maxheight: 0.25,
      },
      uirevision: state.unit + "|" + state.quantity + "|" + state.logX + state.logY,
      xaxis: Object.assign({
        title: { text: escapeMarkup(titles[0]), standoff: 8 },
        type: state.logX ? "log" : "linear",
        nticks: state.logX ? LOG_TICKS : 0,
        automargin: true,
      }, grid),
      yaxis: Object.assign({
        title: { text: "" },
        type: state.logY ? "log" : "linear",
        nticks: state.logY ? LOG_TICKS : 0,
        automargin: true,
      }, grid),
      shapes: [],
      annotations: [],
    };
    if (state.probe !== null) {
      result.shapes.push({
        type: "line", xref: "x", yref: "paper", x0: state.probe, x1: state.probe,
        y0: 0, y1: 1, line: { color: "#57606a", dash: "dash", width: 1 },
      });
    }
    if (!empty) {
      /* The cost axis title stands above the plot area: rotated along the
         axis it would be cut off in a low plot. */
      const lines = titles[1].split("\n");
      result.annotations.push({
        name: "cost-title", text: lines.map(escapeMarkup).join("<br>"),
        xref: "paper", yref: "paper", x: 0, y: 1, xanchor: "left",
        yanchor: "bottom", yshift: 4, align: "left", showarrow: false,
      });
      result.margin.t += Math.round(lines.length * 1.3 * 13) + 4;
    }
    if (empty) {
      result.annotations.push({
        text: escapeMarkup(empty), xref: "paper", yref: "paper",
        x: 0.5, y: 0.5, showarrow: false,
      });
    }
    return result;
  }

  /* --------------------------------------------------------- probe table */

  function cell(row, text, column, value) {
    const td = document.createElement("td");
    td.textContent = text;
    if (column) {
      td.className = "etc-number";
      td.dataset.column = column;
      if (value !== null && value !== undefined) {
        td.dataset.value = String(value);
      }
    }
    row.appendChild(td);
    return td;
  }

  function probeValues(fn) {
    const saved = state.quantity;
    const result = {};
    ["specific", "absolute", "fixed_om"].forEach(function (quantity) {
      state.quantity = quantity;
      const ys = values(fn);
      result[quantity] = ys === null ? null : interpolate(fn.sizes, ys, state.probe);
    });
    state.quantity = saved;
    return result;
  }

  function probeRow(fn) {
    const row = document.createElement("tr");
    row.dataset.id = fn.id;
    row.dataset.size = String(state.probe);
    const name = cell(row, "");
    const swatch = document.createElement("span");
    swatch.className = "etc-swatch";
    swatch.style.color = fn.color;
    name.appendChild(swatch);
    name.appendChild(document.createTextNode(fn.label));
    cell(row, format(state.probe) + " " + fn.size_unit, "size", state.probe);
    const inRange = state.probe >= fn.sizes[0] && state.probe <= fn.sizes[fn.sizes.length - 1];
    const v = inRange ? probeValues(fn) : { specific: null, absolute: null, fixed_om: null };
    const units = {
      specific: fn.currency + "/" + fn.size_unit,
      absolute: fn.currency,
      fixed_om: fn.currency + "/(" + fn.size_unit + "·a)",
    };
    ["specific", "absolute", "fixed_om"].forEach(function (column) {
      const value = v[column];
      let text = value === null ? "" : format(value) + " " + units[column];
      if (inRange && column === "fixed_om" && fn.fixed_om_specific === null) {
        text = "none";
      }
      cell(row, text, column, value);
    });
    let note = "interpolated";
    if (!inRange) {
      note = "outside the size range " + format(fn.sizes[0]) + " to " +
        format(fn.sizes[fn.sizes.length - 1]) + " " + fn.size_unit;
    }
    cell(row, note);
    return row;
  }

  function renderTable(shown) {
    const body = el("etc-probe-table").tBodies[0];
    body.replaceChildren();
    if (state.probe === null || !shown.length) {
      const row = document.createElement("tr");
      const td = cell(row, state.probe === null
        ? "Enter a probe size above 0 to see the values."
        : "No cost function selected.");
      td.colSpan = 6;
      body.appendChild(row);
      return;
    }
    shown.forEach(function (fn) {
      body.appendChild(probeRow(fn));
    });
  }

  /* -------------------------------------------------------------- render */

  function defaultProbe(shown) {
    if (!shown.length) {
      return null;
    }
    const low = Math.min.apply(null, shown.map(function (fn) { return fn.sizes[0]; }));
    const high = Math.max.apply(null, shown.map(function (fn) {
      return fn.sizes[fn.sizes.length - 1];
    }));
    return Number(Math.sqrt(low * high).toPrecision(2));
  }

  function render() {
    const matching = updateFilters();
    const selected = matching.filter(function (fn) { return fn.size_unit === state.unit; });
    const notes = [];
    const others = matching.length - selected.length;
    if (others > 0) {
      notes.push(others + " matching function" + (others === 1 ? " has" : "s have") +
        " another size unit; choose it under Size unit to see " +
        (others === 1 ? "it." : "them."));
    }
    const shown = selected.length > MAX_PLOTTED ? [] : selected;
    if (!state.probeEdited) {
      state.probe = defaultProbe(shown);
      el("etc-probe").value = state.probe === null ? "" : String(state.probe);
    }
    el("etc-probe-label").textContent = "Probe size in " + (state.unit || "size unit");
    let data = [];
    let withoutValues = 0;
    shown.forEach(function (fn) {
      const ys = values(fn);
      if (ys === null) {
        withoutValues += 1;
        return;
      }
      data = data.concat(traces(fn, ys));
    });
    if (withoutValues > 0) {
      notes.push(withoutValues + " shown function" + (withoutValues === 1 ? " has" : "s have") +
        " no fixed O&M cost.");
    }
    let empty = null;
    if (selected.length > MAX_PLOTTED) {
      empty = selected.length + " functions match. Narrow the selection to at most " +
        MAX_PLOTTED + " to plot them.";
    } else if (!data.length) {
      empty = "No cost function to show. Change the selection.";
    }
    el("etc-notes").textContent = notes.join(" ");
    el("etc-count").textContent = shown.length + " of " + FUNCTIONS.length + " functions shown";
    renderTable(shown);
    if (typeof Plotly === "undefined") {
      el("etc-notes").textContent = "plotly.js is not loaded, so the plot cannot be drawn.";
      return Promise.resolve();
    }
    return Plotly.react(el("etc-plot"), data, layout(shown, empty), {
      responsive: true,
      displayModeBar: false,
    });
  }

  /* ------------------------------------------------------------ controls */

  function setupTarget() {
    const years = Object.keys(LEVELS).sort();
    const options = [{ value: ALL, text: "Own price year" }].concat(
      years.map(function (year) { return { value: year, text: year }; })
    );
    state.target = fillSelect(el("etc-target"), options, state.target);
  }

  function setupQuantity() {
    const buttons = document.querySelectorAll(".etc-segments .etc-button");
    function mark() {
      buttons.forEach(function (button) {
        button.setAttribute("aria-pressed", String(button.dataset.quantity === state.quantity));
      });
    }
    buttons.forEach(function (button) {
      button.addEventListener("click", function () {
        state.quantity = button.dataset.quantity;
        mark();
        render();
      });
    });
    mark();
  }

  function setupControls() {
    /* the origin filter is shown only if the page holds several origins */
    el("etc-origin-field").hidden =
      unique(FUNCTIONS.map(function (fn) { return fn.origin; })).length < 2;
    ["origin", "type", "technology", "source", "year"].forEach(function (field) {
      el("etc-" + field).addEventListener("change", function (event) {
        state[field] = event.target.value;
        render();
      });
    });
    el("etc-unit").addEventListener("change", function (event) {
      state.unit = event.target.value;
      state.probeEdited = false;
      render();
    });
    el("etc-target").addEventListener("change", function (event) {
      state.target = event.target.value;
      render();
    });
    const checks = [
      ["etc-installation", "installation"],
      ["etc-tax", "tax"],
      ["etc-band", "band"],
      ["etc-log-x", "logX"],
      ["etc-log-y", "logY"],
      ["etc-minor-grid", "minorGrid"],
    ];
    checks.forEach(function (check) {
      const input = el(check[0]);
      input.checked = Boolean(state[check[1]]);
      input.addEventListener("change", function () {
        state[check[1]] = input.checked;
        render();
      });
    });
    el("etc-probe").addEventListener("input", function (event) {
      const value = parseFloat(event.target.value);
      state.probeEdited = true;  // an emptied field stays empty while typing
      state.probe = value > 0 ? value : null;
      render();
    });
    el("etc-reset").addEventListener("click", function () {
      state.origin = ALL;
      state.type = ALL;
      state.technology = ALL;
      state.source = ALL;
      state.year = ALL;
      state.probeEdited = false;
      render();
    });
  }

  setupTarget();
  setupQuantity();
  setupControls();
  render().then(function () {
    document.body.dataset.ready = "1";
  });
})();
