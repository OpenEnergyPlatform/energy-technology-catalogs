/*
 * SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
 * SPDX-License-Identifier: MIT
 *
 * Resizing of the explorer panes.
 *
 * Two handles (class "etc-split", role "separator") sit in the gaps of the
 * page grid: "split-controls" between the settings pane and the plot,
 * "split-details" between the plot and the table pane. Dragging a handle, or
 * the arrow keys on a focused handle, set one CSS variable on the grid
 * (".etc-app"); the stylesheet takes the pane size from it. Sizes stay within
 * fixed limits and a share of the window, are clamped again when the window
 * changes and are not stored: a reload restores the defaults.
 *
 * The listeners are on the document, so the script does not depend on when
 * Dash renders the layout.
 */
(function () {
  "use strict";

  const STEP_PX = 16;
  const SPLITS = {
    "split-controls": {
      variable: "--etc-controls-width",
      horizontal: true,
      minPx: 280,
      maxPx: 560,
      maxShare: 0.45,
      // size of the pane for a pointer position
      size: function (event, grid) {
        return event.clientX - grid.getBoundingClientRect().left;
      },
      current: function (grid) {
        const pane = grid.querySelector(".etc-pane--controls");
        return pane ? pane.getBoundingClientRect().width : null;
      },
      windowSize: function () { return window.innerWidth; },
    },
    "split-details": {
      variable: "--etc-details-height",
      horizontal: false,
      minPx: 160,
      maxPx: 520,
      maxShare: 0.6,
      size: function (event, grid) {
        const pane = grid.querySelector(".etc-pane--details");
        return pane ? pane.getBoundingClientRect().bottom - event.clientY : null;
      },
      current: function (grid) {
        const pane = grid.querySelector(".etc-pane--details");
        return pane ? pane.getBoundingClientRect().height : null;
      },
      windowSize: function () { return window.innerHeight; },
    },
  };

  let drag = null; // {split, handle, grid, offset}
  let frame = 0;

  function limits(split) {
    const high = Math.max(
      split.minPx, Math.min(split.maxPx, split.maxShare * split.windowSize())
    );
    return [split.minPx, high];
  }

  function clamp(split, value) {
    const range = limits(split);
    return Math.round(Math.min(range[1], Math.max(range[0], value)));
  }

  /* Plotly graphs follow the window size, not the size of their box. */
  function refit() {
    window.cancelAnimationFrame(frame);
    frame = window.requestAnimationFrame(function () {
      refit.silent = true;
      window.dispatchEvent(new Event("resize"));
      refit.silent = false;
    });
  }

  function describe(handle, split, value) {
    const range = limits(split);
    handle.setAttribute("aria-valuemin", String(range[0]));
    handle.setAttribute("aria-valuemax", String(range[1]));
    handle.setAttribute("aria-valuenow", String(Math.round(value)));
  }

  function set(handle, split, grid, value) {
    const size = clamp(split, value);
    grid.style.setProperty(split.variable, size + "px");
    describe(handle, split, size);
    refit();
  }

  function reset(handle, split, grid) {
    grid.style.removeProperty(split.variable);
    handle.removeAttribute("aria-valuenow");
    refit();
  }

  function target(event) {
    const handle = event.target instanceof Element
      ? event.target.closest(".etc-split") : null;
    if (!handle || !SPLITS[handle.id]) {
      return null;
    }
    const grid = handle.closest(".etc-app");
    return grid ? { handle: handle, split: SPLITS[handle.id], grid: grid } : null;
  }

  document.addEventListener("pointerdown", function (event) {
    const found = target(event);
    if (!found || event.button !== 0) {
      return;
    }
    const current = found.split.current(found.grid);
    const pointer = found.split.size(event, found.grid);
    if (current === null || pointer === null) {
      return;
    }
    // keep the distance between the pointer and the pane edge while dragging
    drag = { handle: found.handle, split: found.split, grid: found.grid,
             offset: current - pointer };
    found.handle.setPointerCapture(event.pointerId);
    found.handle.classList.add("etc-split--active");
    event.preventDefault();
  });

  document.addEventListener("pointermove", function (event) {
    if (!drag) {
      return;
    }
    const pointer = drag.split.size(event, drag.grid);
    if (pointer !== null) {
      set(drag.handle, drag.split, drag.grid, pointer + drag.offset);
    }
  });

  function endDrag(event) {
    if (!drag) {
      return;
    }
    drag.handle.classList.remove("etc-split--active");
    if (drag.handle.hasPointerCapture(event.pointerId)) {
      drag.handle.releasePointerCapture(event.pointerId);
    }
    drag = null;
  }

  document.addEventListener("pointerup", endDrag);
  document.addEventListener("pointercancel", endDrag);

  document.addEventListener("dblclick", function (event) {
    const found = target(event);
    if (found) {
      reset(found.handle, found.split, found.grid);
    }
  });

  document.addEventListener("keydown", function (event) {
    const found = target(event);
    if (!found) {
      return;
    }
    const split = found.split;
    const current = split.current(found.grid);
    if (current === null) {
      return;
    }
    const grow = split.horizontal ? "ArrowRight" : "ArrowUp";
    const shrink = split.horizontal ? "ArrowLeft" : "ArrowDown";
    const range = limits(split);
    let value = null;
    if (event.key === grow) {
      value = current + STEP_PX;
    } else if (event.key === shrink) {
      value = current - STEP_PX;
    } else if (event.key === "Home") {
      value = range[0];
    } else if (event.key === "End") {
      value = range[1];
    } else if (event.key === "Escape") {
      reset(found.handle, split, found.grid);
      event.preventDefault();
      return;
    }
    if (value !== null) {
      set(found.handle, split, found.grid, value);
      event.preventDefault();
    }
  });

  /* A smaller window can push a dragged size beyond its share: clamp again. */
  window.addEventListener("resize", function () {
    if (refit.silent) {
      return;
    }
    Object.keys(SPLITS).forEach(function (id) {
      const handle = document.getElementById(id);
      const grid = handle ? handle.closest(".etc-app") : null;
      if (!grid) {
        return;
      }
      const split = SPLITS[id];
      const chosen = parseFloat(grid.style.getPropertyValue(split.variable));
      if (!Number.isNaN(chosen) && clamp(split, chosen) !== chosen) {
        set(handle, split, grid, chosen);
      }
    });
  });
})();
