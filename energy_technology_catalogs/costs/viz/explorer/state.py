"""Pure functions behind the callbacks of the cost function explorer.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT

Ported from the Uni Kassel cost function module v3.0.0 and extended by
price index choices, curve styles, fitting, calibration and exports.

The module holds no cost logic and does not import Dash: it translates the
values of browser stores and controls into calls of the public API of
``costs``, ``costs.viz``, ``costs.export`` and ``sources`` and back.
Everything that goes into or comes out of a browser store is
JSON-serialisable (dicts, lists, str, numbers, bool, None). A function is
identified by its data *origin* and its key (``FunctionRef``) and travels as
``[origin, technology, source, investment_year]``; cost functions travel as
the dictionaries of ``CostFunction.to_dict``.

Origins are the catalog readings ticked on the data tab (loaded once per
process by :func:`load_origin` and treated as read-only), the registry
passed to the app, one origin per uploaded file and the session origin of
fitted and calibrated functions. The functions a user adds live in the
browser store ``extra`` as ``{"origin", "label", "function"}`` entries;
:func:`build_collection` puts everything into a new
``CostFunctionCollection`` per request. The same key may occur in several
origins; within one origin a key that is taken gets a numbered source
suffix (``" (2)"``, ``" (3)"``) instead of failing.
"""

from __future__ import annotations

import base64
import binascii
import json
import logging
import math
import re
import tempfile
import threading
import time
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, TypeAlias, cast

import numpy as np
import pandas as pd

from energy_technology_catalogs.costs import (
    CostBasis,
    CostForm,
    CostFunction,
    CostFunctionCollection,
    CostFunctionKey,
    CostFunctionRegistry,
    FitResult,
    FunctionRef,
    OriginInfo,
    OutputUncertaintyMode,
    PriceIndex,
    TechnologyType,
    UncertainCostFunction,
    calibrate_to_point,
    fit_cost_form,
    form_from_dict,
    read_cost_functions,
)
from energy_technology_catalogs.costs.export import workbook_bytes
from energy_technology_catalogs.costs.viz import (
    CurveSettings,
    PlotSettings,
    currency_label,
    curves_to_frame,
    plot_fit,
    probe,
    style_sequence,
)
from energy_technology_catalogs.sources import catalog_attribution, load_collection


logger = logging.getLogger(__name__)

CATALOG = "kww_technikkatalog"
"""Catalog shown by the explorer."""

CATALOG_ORIGINS = ("kww_technikkatalog:oep", "kww_technikkatalog:snapshot")
"""Catalog origins offered on the data tab (names of
``sources.load_collection``)."""

SOURCE_CHOICES = ("auto", "oep", "snapshot", "none")
"""Values of ``--source``: which catalog origins are ticked at the start,
see :func:`default_origins`."""

SESSION_ORIGIN = "session"
"""Origin of the functions fitted or calibrated in the browser session."""
SESSION_LABEL = "Fitted and calibrated"

GIVEN_ORIGIN = "given"
"""Origin of the registry passed to ``create_app``."""
GIVEN_LABEL = "Functions passed to the app"

FILE_PREFIX = "file:"
"""Prefix of the origin name of an uploaded file."""

MAX_SESSION_FUNCTIONS = 500
"""Most functions a user can add to one browser session."""

FITTED_SOURCE = "fitted (session)"
CALIBRATED_SOURCE = "calibrated (session)"

ROW_FIELDS = ("technology_type", "technology", "origin", "source", "investment_year")
"""Fields of a selection row, in the order of the cascade."""

FIT_KINDS = (
    "power_law",
    "linear",
    "polynomial",
    "logarithmic",
    "exponential",
    "constant",
    "piecewise_linear",
)
"""Form kinds offered for fitting."""

CALIBRATION_METHODS = ("proportional", "vertical_shift", "coefficient")
"""Methods of ``calibrate_to_point``."""

DASH_NAMES = ("solid", "dot", "dash", "longdash", "dashdot", "longdashdot")
"""Plotly dash patterns allowed in the curve style table."""

STYLE_WIDTH_RANGE = (0.5, 8.0)
"""Smallest and largest line width in px."""

PRICE_INDEX_NAMES = {
    "default": "Destatis producer prices",
    "constant": "Constant rate",
    "file": "From a file",
}
"""Display name of each price index choice."""

CONSTANT_INDEX_YEARS = (1950, 2060)
"""First and last year with a rate in the constant-rate index."""


def _default_target_year() -> int:
    """Last year with a rate in the packaged price index."""
    rates = PriceIndex.default().rates
    return max(rates) if rates else 2025


CONTROLS: dict[str, Any] = {
    "quantity": "specific",
    "include_installation": True,
    "include_tax": False,
    "extrapolate": False,
    "mark_range_limits": True,
    "size_min": None,
    "size_max": None,
    "log_x": True,
    "log_y": False,
    "minor_grid": False,
    "show_uncertainty": True,
    "distribution": "data",
    "output_mode": "relative_mean_preserving",
    "q_low": 0.05,
    "q_high": 0.95,
    "coverage": 0.90,
    "adjust_prices": False,
    "target_year": _default_target_year(),
    "price_index": "default",
    "compare_index": "none",
    "constant_rate_percent": 2.0,
    "size_unit": None,
    "probe_size": None,
    "title": "",
    "font_size": 13,
    "band_opacity": 0.18,
}
"""Control id and default value of every setting of the explorer."""

CHOICES: dict[str, tuple[str, ...]] = {
    "quantity": ("specific", "absolute", "fixed_om"),
    "distribution": ("data", "uniform", "triangular", "normal", "laplace"),
    "output_mode": ("relative_mean_preserving", "relative"),
    "price_index": ("default", "constant", "file"),
    "compare_index": ("none", "default", "constant", "file"),
}
"""Allowed values of the controls with a fixed set of options."""

CONTROL_LABELS: dict[str, str] = {
    "quantity": "Quantity",
    "include_installation": "Include planning and installation",
    "include_tax": "Include value-added tax",
    "extrapolate": "Extrapolate outside the size range",
    "mark_range_limits": "Mark values outside the size range",
    "size_min": "Smallest size",
    "size_max": "Largest size",
    "log_x": "Logarithmic size axis",
    "log_y": "Logarithmic cost axis",
    "minor_grid": "Minor gridlines",
    "show_uncertainty": "Show uncertainty",
    "distribution": "Distribution",
    "output_mode": "Output mode",
    "q_low": "Lower quantile",
    "q_high": "Upper quantile",
    "coverage": "Coverage",
    "adjust_prices": "Adjust prices",
    "target_year": "Target price year",
    "price_index": "Price index",
    "compare_index": "Comparison index",
    "constant_rate_percent": "Constant rate in %",
    "size_unit": "Size unit",
    "probe_size": "Probe size",
    "title": "Title",
    "font_size": "Font size",
    "band_opacity": "Band opacity",
}
"""Display name of every control, used in messages and labels."""

DETAILS_COLUMNS = [
    "Function",
    "Technology type",
    "Form",
    "Parameters",
    "Cost basis",
    "Size min",
    "Size max",
    "Size unit",
    "Currency",
    "Price year",
    "Installation included",
    "Installation share",
    "Fixed O&M",
    "Lifetime in a",
    "Tax rate",
    "Uncertainty lower",
    "Uncertainty upper",
]
"""Columns of :func:`details_table`."""

_SESSION_FORMAT = "etc-explorer-session"
_SESSION_VERSION = 2
_COLOR = re.compile(r"^#[0-9a-fA-F]{6}$")
_TRUE_WORDS = {"true", "yes", "on", "1"}
_FALSE_WORDS = {"false", "no", "off", "0", ""}
_UNCERTAINTY_KEYS = ("parameter_uncertainty", "output_uncertainty", "output_mode")
_READING_LABELS = {"oep": "OEP", "snapshot": "snapshot"}

_Loaded: TypeAlias = tuple[OriginInfo, CostFunctionRegistry]
_cache: dict[str, _Loaded] = {}
_failures: dict[str, tuple[float, _Loaded]] = {}
_cache_lock = threading.Lock()

FAILURE_RETRY_S = 60.0
"""Seconds after a failed load of a catalog origin before it is tried
again; until then the failure is returned at once (every callback of the
explorer builds the collection)."""


# ----------------------------------------------------------------------
# Conversion between functions, references and store values
# ----------------------------------------------------------------------


def _json_default(value: Any) -> Any:
    """Convert numpy values for ``json.dumps``."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, tuple):
        return list(value)
    raise TypeError(f"{type(value).__name__} is not JSON serialisable.")


def _jsonable(value: Any) -> Any:
    """Plain JSON value of ``value`` (dicts, lists, str, numbers, None)."""
    return json.loads(json.dumps(value, default=_json_default))


def function_to_dict(function: CostFunction) -> dict[str, Any]:
    """Store value of a cost function.

    :param function: Cost function.
    :return: JSON-serialisable dictionary of ``function.to_dict()``.
    """
    return _jsonable(function.to_dict())


def function_from_dict(data: Mapping[str, Any]) -> CostFunction:
    """Cost function from a store value.

    :param data: Dictionary of :func:`function_to_dict`.
    :return: An ``UncertainCostFunction`` if the dictionary holds
        uncertainty entries, otherwise a ``CostFunction``.
    :raises ValueError: If the dictionary does not describe a function.
    :raises TypeError: For values of a wrong type.
    """
    if not isinstance(data, Mapping):
        raise TypeError(f"Expected a dictionary, got {type(data).__name__}.")
    if any(key in data for key in _UNCERTAINTY_KEYS):
        return UncertainCostFunction.from_dict(data)
    return CostFunction.from_dict(data)


def _key_list(key: CostFunctionKey) -> list[Any]:
    """``[technology, source, investment_year]`` of a key."""
    return [key.technology, key.source, key.investment_year]


def ref_to_list(ref: FunctionRef) -> list[Any]:
    """Store value of a function reference.

    :param ref: Reference.
    :return: ``[origin, technology, source, investment_year]``.
    """
    return [ref.origin, *_key_list(ref.key)]


def ref_from_list(value: Sequence[Any]) -> FunctionRef:
    """Function reference from a store value.

    :param value: ``[origin, technology, source, investment_year]``.
    :return: The reference.
    :raises ValueError: If ``value`` has not four entries or a year that is
        not a whole number.
    """
    if isinstance(value, str) or len(value) != 4:
        raise ValueError(f"Expected [origin, technology, source, year], got {value!r}.")
    origin, technology, source, year = value
    return FunctionRef(
        str(origin), CostFunctionKey(str(technology), str(source), int(year))
    )


def _store_key(ref: FunctionRef) -> str:
    """String key of a function in a JSON object (unambiguous)."""
    return json.dumps(ref_to_list(ref))


def function_label(function: CostFunction) -> str:
    """Legend label ``"technology | source | year"`` of a function."""
    return function.name


# ----------------------------------------------------------------------
# Origins: catalog readings, the given registry, files and the session
# ----------------------------------------------------------------------


def clear_catalog_cache() -> None:
    """Forget the loaded catalog origins, e.g. in tests or after an update."""
    with _cache_lock:
        _cache.clear()
        _failures.clear()


def catalog_label(name: str) -> str:
    """Display text of a catalog origin, as ``sources.load_collection`` sets it.

    :param name: One of :data:`CATALOG_ORIGINS`.
    :return: e.g. ``"<catalog title> (OEP)"``.
    :raises ValueError: For another name.
    """
    if name not in CATALOG_ORIGINS:
        raise ValueError(
            f"origin must be one of {', '.join(CATALOG_ORIGINS)}, got {name!r}."
        )
    catalog, reading = name.split(":", 1)
    title = catalog_attribution(catalog).get("title", catalog)
    return f"{title} ({_READING_LABELS[reading]})"


def load_origin(name: str) -> tuple[OriginInfo, CostFunctionRegistry]:
    """One catalog origin, loaded once per process.

    :param name: One of :data:`CATALOG_ORIGINS`.
    :return: The description of the origin and its registry (shared; treat
        it as read-only). A reading that fails gives ``failed=True``, the
        reason in ``message`` and an empty registry; it is tried again
        after :data:`FAILURE_RETRY_S` seconds or
        :func:`clear_catalog_cache`.
    :raises ValueError: For an unknown name.
    """
    if name not in CATALOG_ORIGINS:
        raise ValueError(
            f"origin must be one of {', '.join(CATALOG_ORIGINS)}, got {name!r}."
        )
    with _cache_lock:
        if name in _cache:
            return _cache[name]
        failed = _failures.get(name)
        if failed is not None and time.monotonic() - failed[0] < FAILURE_RETRY_S:
            return failed[1]
    # load outside the lock: a slow or unreachable reading must not block
    # the requests for the other origins
    catalog, reading = name.split(":", 1)
    collection = load_collection([(catalog, reading)])
    info = collection.info(name)
    result = info, collection.registry(name)
    with _cache_lock:
        if info.failed:
            _failures[name] = (time.monotonic(), result)
            return result
        _failures.pop(name, None)
        # two requests may have loaded at once: all use the first result
        return _cache.setdefault(name, result)


def default_origins(source: str) -> list[str]:
    """Catalog origins ticked at the start for a ``--source`` choice.

    :param source: ``"auto"`` (the OEP if it loads, else the snapshot),
        ``"oep"``, ``"snapshot"`` or ``"none"``.
    :return: Names of :data:`CATALOG_ORIGINS`.
    :raises ValueError: For another ``source``.
    """
    if source not in SOURCE_CHOICES:
        raise ValueError(
            f"source must be one of {', '.join(SOURCE_CHOICES)}, got {source!r}."
        )
    if source == "none":
        return []
    if source == "auto":
        oep = f"{CATALOG}:oep"
        return [oep] if not load_origin(oep)[0].failed else [f"{CATALOG}:snapshot"]
    return [f"{CATALOG}:{source}"]


def _unique(function: CostFunction, taken: set[CostFunctionKey]) -> CostFunction:
    """The function with a numbered source suffix if its key is taken."""
    if function.key not in taken:
        return function
    number = 2
    while True:
        candidate = replace(function, source=f"{function.source} ({number})")
        if candidate.key not in taken:
            return candidate
        number += 1


def _extra_kind(origin: str) -> str:
    return "session" if origin == SESSION_ORIGIN else "file"


def build_collection(
    origins: Sequence[str] | None,
    extra: Sequence[Mapping[str, Any]] | None,
    given: CostFunctionRegistry | None = None,
) -> CostFunctionCollection:
    """Collection of the origins of a browser session.

    Order of the origins: the ticked catalog origins (in the order of
    :data:`CATALOG_ORIGINS`), :data:`GIVEN_ORIGIN`, one origin per uploaded
    file, :data:`SESSION_ORIGIN`.

    :param origins: Names of the ticked catalog origins; other names are
        ignored. A failed origin is added without functions.
    :param extra: Entries ``{"origin", "label", "function"}`` of the store
        ``extra``; unreadable entries are skipped with a logged warning, a
        key taken within the same origin gets a numbered source suffix.
    :param given: Registry passed to the app, or None.
    :return: A new collection; the cached registries and ``given`` are not
        changed.
    """
    collection = CostFunctionCollection()
    wanted = set(origins or [])
    for name in CATALOG_ORIGINS:
        if name in wanted:
            info, registry = load_origin(name)
            collection.add_origin(info, registry)
    if given is not None:
        collection.add_origin(
            OriginInfo(
                GIVEN_ORIGIN,
                GIVEN_LABEL,
                "given",
                message=f"{len(given)} cost functions passed to the app.",
            ),
            given,
        )
    grouped: dict[str, tuple[str, list[CostFunction]]] = {}
    for entry in extra or []:
        try:
            origin = str(entry["origin"])
            if origin != SESSION_ORIGIN and not origin.startswith(FILE_PREFIX):
                raise ValueError(f"'{origin}' is no origin of added functions")
            function = function_from_dict(entry["function"])
        except (KeyError, TypeError, ValueError) as error:
            logger.warning("Session function skipped: %s", error)
            continue
        label = str(entry.get("label") or origin)
        grouped.setdefault(origin, (label, []))[1].append(function)
    order = sorted(grouped, key=lambda origin: origin == SESSION_ORIGIN)
    for origin in order:
        label, functions = grouped[origin]
        taken: set[CostFunctionKey] = set()
        unique = []
        for function in functions:
            function = _unique(function, taken)
            taken.add(function.key)
            unique.append(function)
        noun = "file" if origin != SESSION_ORIGIN else "session"
        collection.add_origin(
            OriginInfo(
                origin,
                label,
                _extra_kind(origin),
                message=f"{len(unique)} cost functions added in this {noun}.",
            ),
            unique,
        )
    return collection


def _decode_upload(content_base64: str | None) -> bytes:
    """Bytes of a ``dcc.Upload`` content string (with or without prefix)."""
    if not content_base64:
        raise ValueError("The file is empty.")
    text = content_base64
    if text.startswith("data:") and "," in text:
        text = text.split(",", 1)[1]
    try:
        return base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError) as error:
        raise ValueError("The file content could not be decoded.") from error


def read_upload(filename: str, content_base64: str | None) -> tuple[list[dict], str]:
    """Read an uploaded CSV, Excel or JSON file of cost functions.

    :param filename: Name of the file; its suffix selects the format.
    :param content_base64: Content as sent by ``dcc.Upload``
        (``data:...;base64,<data>``) or plain base64.
    :return: Store values of the functions (at most
        :data:`MAX_SESSION_FUNCTIONS`) and a status message. Never raises:
        a file that cannot be read gives an empty list and the reason.
    """
    name = Path(filename or "").name
    suffix = Path(name).suffix.lower()
    if suffix not in (".csv", ".xlsx", ".json"):
        return [], f"'{name}' is not a .csv, .xlsx or .json file."
    try:
        data = _decode_upload(content_base64)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / f"upload{suffix}"
            path.write_bytes(data)
            functions = read_cost_functions(path)
    except Exception as error:  # noqa: BLE001 - shown to the user
        logger.info("Upload '%s' rejected: %s", name, error)
        return [], f"'{name}' could not be read: {error}"
    message = f"Read {len(functions)} cost functions from '{name}'."
    if len(functions) > MAX_SESSION_FUNCTIONS:
        functions = functions[:MAX_SESSION_FUNCTIONS]
        message += f" Only the first {MAX_SESSION_FUNCTIONS} are kept."
    return [function_to_dict(function) for function in functions], message


def upload_origin(
    extra: Sequence[Mapping[str, Any]] | None, filename: str
) -> tuple[str, str]:
    """Name and display text of the origin of an uploaded file.

    :param extra: Current entries of the store ``extra``.
    :param filename: Name of the uploaded file.
    :return: ``("file:<filename>", "<filename>")``; if that origin exists,
        ``("file:<filename> (2)", "<filename> (2)")`` and so on.
    """
    name = Path(filename or "").name or "file"
    taken = {str(entry.get("origin")) for entry in extra or []}
    label = name
    number = 2
    while f"{FILE_PREFIX}{label}" in taken:
        label = f"{name} ({number})"
        number += 1
    return f"{FILE_PREFIX}{label}", label


def add_session_functions(
    collection: CostFunctionCollection,
    extra: Sequence[Mapping[str, Any]] | None,
    new_functions: Sequence[Mapping[str, Any]],
    origin: str,
    label: str,
) -> tuple[list[dict], str]:
    """Add functions to the store ``extra``.

    :param collection: Collection built from ``extra`` (and the catalog
        origins); the keys of ``origin`` in it count as taken.
    :param extra: Current entries ``{"origin", "label", "function"}``.
    :param new_functions: Store values to add (uploaded, fitted or
        calibrated functions).
    :param origin: :data:`SESSION_ORIGIN` or a name of
        :func:`upload_origin`.
    :param label: Display text of the origin.
    :return: The new store value and a message. A key that exists in the
        same origin gets a numbered source suffix; functions beyond
        :data:`MAX_SESSION_FUNCTIONS` (all origins together) are not added.
    """
    store = [dict(entry) for entry in extra or []]
    taken: set[CostFunctionKey] = set()
    if origin in {info.name for info in collection.origins()}:
        taken = {function.key for function in collection.registry(origin)}
    added = renamed = skipped = invalid = 0
    for data in new_functions:
        if len(store) >= MAX_SESSION_FUNCTIONS:
            skipped += 1
            continue
        try:
            function = function_from_dict(data)
        except (ValueError, TypeError):
            invalid += 1
            continue
        unique = _unique(function, taken)
        renamed += unique is not function
        taken.add(unique.key)
        store.append(
            {"origin": origin, "label": label, "function": function_to_dict(unique)}
        )
        added += 1
    parts = [f"Added {added} cost functions."]
    if renamed:
        parts.append(f"{renamed} got a numbered source because the key existed.")
    if invalid:
        parts.append(f"{invalid} could not be read.")
    if skipped:
        parts.append(
            f"{skipped} were not added: a session holds at most "
            f"{MAX_SESSION_FUNCTIONS} functions."
        )
    return store, " ".join(parts)


def remove_origin_functions(
    extra: Sequence[Mapping[str, Any]] | None, origin: str
) -> list[dict]:
    """Store ``extra`` without the functions of one origin.

    :param extra: Current entries.
    :param origin: Name of a file origin or :data:`SESSION_ORIGIN`.
    :return: New list of entries.
    """
    return [dict(entry) for entry in extra or [] if entry.get("origin") != origin]


def origin_labels(collection: CostFunctionCollection) -> dict[str, str]:
    """Display text by origin name of a collection."""
    return {info.name: info.label for info in collection.origins()}


def origin_status(collection: CostFunctionCollection) -> list[dict]:
    """Load state of every origin, for the table on the data tab.

    :param collection: Collection of the session.
    :return: Per origin in collection order: ``name``, ``label``, ``kind``,
        ``n_functions``, ``n_issues``, ``message`` and ``failed``.
    """
    return [
        {
            "name": info.name,
            "label": info.label,
            "kind": info.kind,
            "n_functions": len(collection.registry(info.name)),
            "n_issues": info.n_issues,
            "message": info.message,
            "failed": info.failed,
        }
        for info in collection.origins()
    ]


def _plural(number: int, word: str) -> str:
    return f"{number} {word}{'' if number == 1 else 's'}"


def status_text(collection: CostFunctionCollection) -> str:
    """Header line: number of functions and origins, failed origins.

    :param collection: Collection of the session.
    :return: e.g. ``"191 cost functions from 2 origins; <label>: not
        loaded"``; origins without functions are not counted.
    """
    holding = [
        info for info in collection.origins() if len(collection.registry(info.name))
    ]
    text = (
        f"{_plural(len(collection), 'cost function')} from "
        f"{_plural(len(holding), 'origin')}"
    )
    for info in collection.origins():
        if info.failed:
            text += f"; {info.label}: not loaded"
    return text


def comparison_note(collection: CostFunctionCollection) -> str:
    """Comparison of the catalog origins that hold functions.

    :param collection: Collection of the session.
    :return: ``OriginComparison.summary()`` for every pair of catalog
        origins, joined by ``"; "``; empty for fewer than two.
    """
    names = [
        info.name
        for info in collection.origins()
        if info.kind == "catalog" and len(collection.registry(info.name))
    ]
    return "; ".join(
        collection.compare(first, second).summary()
        for i, first in enumerate(names)
        for second in names[i + 1 :]
    )


def attributions(
    collection: CostFunctionCollection, origins: Iterable[str] | None = None
) -> list[dict]:
    """Distinct attributions of the origins that hold functions.

    :param collection: Collection of the session.
    :param origins: Names of the origins to look at; all if None.
    :return: Attribution dictionaries (``title``, ``license``,
        ``attribution``, ``url``) in origin order, each once.
    """
    wanted = None if origins is None else set(origins)
    result: list[dict] = []
    for info in collection.origins():
        if wanted is not None and info.name not in wanted:
            continue
        if not info.attribution or not len(collection.registry(info.name)):
            continue
        attribution = dict(info.attribution)
        if attribution not in result:
            result.append(attribution)
    return result


# ----------------------------------------------------------------------
# Selection rows
# ----------------------------------------------------------------------


def empty_row() -> dict[str, Any]:
    """Selection row without criteria (selects nothing)."""
    return dict.fromkeys(ROW_FIELDS)


def _wanted(field: str, value: Any) -> set[Any] | None:
    """Accepted values of a row field, or None if the field is not set."""
    values = value if isinstance(value, list | tuple) else [value]
    values = [v for v in values if v is not None and v != ""]
    if not values:
        return None
    if field == "investment_year":
        years = set()
        for v in values:
            try:
                years.add(int(v))
            except (TypeError, ValueError):
                continue
        return years
    return {str(v) for v in values}


def _field_value(ref: FunctionRef, function: CostFunction, field: str) -> Any:
    """Value of a row field of a function."""
    if field == "technology_type":
        return function.technology_type.value
    if field == "origin":
        return ref.origin
    return getattr(function, field)


def _cascade(
    collection: CostFunctionCollection, row: Mapping[str, Any]
) -> tuple[dict[str, list[dict]], dict[str, Any]]:
    """Options with counts and the row without values outside them."""
    labels = origin_labels(collection)
    position = {name: i for i, name in enumerate(labels)}
    candidates = collection.items()
    options: dict[str, list[dict]] = {}
    cleaned: dict[str, Any] = {}
    for field in ROW_FIELDS:
        counts: dict[Any, int] = {}
        for ref, function in candidates:
            value = _field_value(ref, function, field)
            counts[value] = counts.get(value, 0) + 1
        if field == "origin":
            ordered = sorted(counts.items(), key=lambda item: position[item[0]])
        else:
            ordered = sorted(counts.items(), key=lambda item: item[0])
        options[field] = [
            {
                "label": f"{_option_label(field, value, labels)} ({count})",
                "value": value,
            }
            for value, count in ordered
        ]
        wanted = _wanted(field, row.get(field))
        raw = row.get(field)
        if wanted is None:
            cleaned[field] = None
            continue
        kept = wanted & set(counts)
        if isinstance(raw, list | tuple):
            cleaned[field] = [
                v for v in raw if (_wanted(field, v) or set()) & kept
            ] or None
        else:
            cleaned[field] = raw if kept else None
        if kept:
            candidates = [
                (ref, f) for ref, f in candidates if _field_value(ref, f, field) in kept
            ]
    return options, cleaned


def _option_label(field: str, value: Any, labels: Mapping[str, str]) -> str:
    """Display text of an option value."""
    if field == "technology_type":
        return TechnologyType(value).label()
    if field == "origin":
        return labels.get(value, value)
    return str(value)


def row_options(
    collection: CostFunctionCollection, row: Mapping[str, Any]
) -> dict[str, list[dict]]:
    """Cascading dropdown options of a selection row.

    The options of a field are the values among the functions that match
    the fields before it (order :data:`ROW_FIELDS`); the label carries the
    number of those functions. Origin options show the origin's display
    text and keep the order of the collection.

    :param collection: Functions to choose from.
    :param row: Current row; each field None, a value or a list of values.
    :return: ``{field: [{"label": "<text> (<count>)", "value": value}]}``.
    """
    return _cascade(collection, row)[0]


def clean_row(collection: CostFunctionCollection, row: Mapping[str, Any]) -> dict:
    """Row without values that are no longer among the options.

    :param collection: Functions to choose from.
    :param row: Current row.
    :return: New row; fields whose values all dropped out become None (an
        origin that was removed, for example).
    """
    return _cascade(collection, row)[1]


def resolve_selection(
    collection: CostFunctionCollection, rows: Sequence[Mapping[str, Any]]
) -> list[FunctionRef]:
    """References of the functions selected by the rows.

    A row selects the functions that match all its set fields; a row
    without any set field selects nothing. A row without an origin selects
    the matching functions of every origin (that is how origins are
    compared).

    :param collection: Functions to choose from.
    :param rows: Selection rows.
    :return: Union of the rows without duplicates; rows in order, functions
        of a row sorted by technology, source, investment year and origin
        (in collection order).
    """
    position = {info.name: i for i, info in enumerate(collection.origins())}
    items = collection.items()
    refs: list[FunctionRef] = []
    seen: set[FunctionRef] = set()
    for row in rows:
        criteria = {field: _wanted(field, row.get(field)) for field in ROW_FIELDS}
        if all(value is None for value in criteria.values()):
            continue
        found = [
            ref
            for ref, function in items
            if all(
                wanted is None or _field_value(ref, function, field) in wanted
                for field, wanted in criteria.items()
            )
        ]
        found.sort(
            key=lambda r: (
                r.key.technology,
                r.key.source,
                r.key.investment_year,
                position[r.origin],
            )
        )
        for ref in found:
            if ref not in seen:
                seen.add(ref)
                refs.append(ref)
    return refs


def selected_functions(
    collection: CostFunctionCollection, rows: Sequence[Mapping[str, Any]]
) -> list[tuple[FunctionRef, CostFunction]]:
    """References and functions selected by the rows.

    :param collection: Functions to choose from.
    :param rows: Selection rows, see :func:`resolve_selection`.
    :return: Pairs in the order of :func:`resolve_selection`.
    """
    return chosen_functions(collection, resolve_selection(collection, rows))


def chosen_functions(
    collection: CostFunctionCollection, refs: Iterable[FunctionRef]
) -> list[tuple[FunctionRef, CostFunction]]:
    """References and functions of ``refs`` that are in the collection.

    :param collection: Functions to choose from.
    :param refs: References, e.g. from the store ``selected``; references
        of removed origins are left out.
    :return: Pairs in the order of ``refs``.
    """
    result = []
    for ref in refs:
        function = collection.get(ref)
        if function is not None:
            result.append((ref, function))
    return result


def add_row(
    rows: Sequence[Mapping[str, Any]], template: Mapping[str, Any] | None = None
) -> list[dict]:
    """Rows with one more row at the end.

    :param rows: Current rows (not changed).
    :param template: Values of the new row; None adds an empty row.
    :return: New list of rows.
    """
    new = empty_row() if template is None else json.loads(json.dumps(template))
    return [dict(row) for row in rows] + [new]


def remove_row(rows: Sequence[Mapping[str, Any]], index: int) -> list[dict]:
    """Rows without the row at ``index``; at least one (empty) row stays.

    :param rows: Current rows (not changed).
    :param index: Position of the row to remove; out of range changes
        nothing.
    :return: New list of rows.
    """
    result = [dict(row) for row in rows]
    if 0 <= index < len(result):
        del result[index]
    return result or [empty_row()]


# ----------------------------------------------------------------------
# Controls
# ----------------------------------------------------------------------


def _number(value: Any) -> float | None:
    """Float of a browser value; None for empty input.

    :raises ValueError: If the value is not a finite number.
    """
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if isinstance(value, bool):
        raise ValueError("not a number")
    if isinstance(value, str):
        value = value.strip().replace(",", ".")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("not a finite number")
    return number


def _flag(value: Any) -> bool | None:
    """Boolean of a switch or checklist value; None if not readable."""
    if isinstance(value, bool):
        return value
    if isinstance(value, list | tuple):
        return len(value) > 0
    if isinstance(value, int | float) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in _TRUE_WORDS:
            return True
        if text in _FALSE_WORDS:
            return False
    return None


class _Reader:
    """Read control values, falling back to defaults with messages."""

    def __init__(self, values: Mapping[str, Any]) -> None:
        self.values = values
        self.messages: list[str] = []

    def reject(self, name: str, reason: str) -> None:
        self.messages.append(
            f"{CONTROL_LABELS[name]}: {reason}; the default "
            f"({_default_text(name)}) is used."
        )

    def flag(self, name: str) -> bool:
        value = self.values.get(name, CONTROLS[name])
        result = _flag(value)
        if result is None:
            self.reject(name, f"{value!r} is not on or off")
            return bool(CONTROLS[name])
        return result

    def choice(self, name: str) -> str:
        value = self.values.get(name, CONTROLS[name])
        if value is None or value == "":
            return str(CONTROLS[name])
        if value not in CHOICES[name]:
            self.reject(name, f"{value!r} is not one of {', '.join(CHOICES[name])}")
            return str(CONTROLS[name])
        return str(value)

    def number(
        self,
        name: str,
        low: float | None = None,
        high: float | None = None,
        *,
        open_low: bool = False,
        open_high: bool = False,
        whole: bool = False,
    ) -> float | None:
        value = self.values.get(name, CONTROLS[name])
        try:
            number = _number(value)
        except (TypeError, ValueError):
            self.reject(name, f"{value!r} is not a number")
            return _number(CONTROLS[name])
        if number is None:
            return _number(CONTROLS[name])
        too_low = low is not None and (number <= low if open_low else number < low)
        too_high = high is not None and (number >= high if open_high else number > high)
        if too_low or too_high or (whole and not number.is_integer()):
            self.reject(name, f"{value!r} is outside {_range_text(low, high, whole)}")
            return _number(CONTROLS[name])
        return number


def _default_text(name: str) -> str:
    """Default of a control for messages."""
    default = CONTROLS[name]
    return "empty" if default in (None, "") else str(default)


def _range_text(low: float | None, high: float | None, whole: bool) -> str:
    """Allowed range of a number for messages."""
    kind = "whole numbers" if whole else "numbers"
    if low is not None and high is not None:
        return f"the {kind} from {low:g} to {high:g}"
    if low is not None:
        return f"the {kind} above {low:g}"
    return f"the {kind} below {high:g}"


def settings_from_controls(
    values: Mapping[str, Any],
    file_rates: Mapping[Any, float] | None = None,
    style_overrides: Mapping[str, Mapping[str, Any]] | None = None,
    refs: Iterable[FunctionRef] | None = None,
) -> tuple[CurveSettings, PlotSettings, list[str]]:
    """Curve and plot settings from the raw values of the controls.

    :param values: Browser values by control id (see :data:`CONTROLS`);
        missing ids use their default. Numbers may be text with a decimal
        comma, switches booleans or checklist lists.
    :param file_rates: Rates of an uploaded price index ``{year: rate}``,
        used if the ``price_index`` control is ``"file"``.
    :param style_overrides: Curve style overrides of
        :func:`apply_style_edit`.
    :param refs: References of the functions that can be drawn; style
        overrides of other functions are left out (see
        :func:`styles_for_plot`).
    :return: Curve settings, plot settings and one message per value that
        was invalid and replaced by its default.
    """
    read = _Reader(values)
    size_min = read.number("size_min", 0.0, open_low=True)
    size_max = read.number("size_max", 0.0, open_low=True)
    if size_min is not None and size_max is not None and size_min > size_max:
        read.reject("size_max", "it is smaller than the smallest size")
        size_min = size_max = None
    q_low = read.number("q_low", 0.0, 1.0, open_low=True, open_high=True)
    q_high = read.number("q_high", 0.0, 1.0, open_low=True, open_high=True)
    assert q_low is not None and q_high is not None
    if q_low >= q_high:
        read.reject("q_high", "it is not above the lower quantile")
        q_low, q_high = float(CONTROLS["q_low"]), float(CONTROLS["q_high"])
    coverage = read.number("coverage", 0.0, 1.0, open_low=True, open_high=True)
    target_year = read.number("target_year", 1900, 2200, whole=True)
    adjust = read.flag("adjust_prices")
    price_index = None
    if adjust:
        price_index, _ = build_price_indices(values, file_rates, reader=read)
    size_unit = values.get("size_unit", CONTROLS["size_unit"]) or None
    curve = CurveSettings(
        size_min=size_min,
        size_max=size_max,
        include_installation=read.flag("include_installation"),
        include_tax=read.flag("include_tax"),
        extrapolate=read.flag("extrapolate"),
        target_year=int(target_year) if adjust and target_year is not None else None,
        price_index=price_index,
        show_uncertainty=read.flag("show_uncertainty"),
        distribution=read.choice("distribution"),
        output_mode=OutputUncertaintyMode(read.choice("output_mode")),
        coverage=float(coverage if coverage is not None else CONTROLS["coverage"]),
        quantiles=(float(q_low), float(q_high)),
        size_unit=None if size_unit is None else str(size_unit),
    )
    font_size = read.number("font_size", 6, 40, whole=True)
    opacity = read.number("band_opacity", 0.0, 1.0)
    title = str(values.get("title") or "").strip()
    plot = PlotSettings(
        quantity=read.choice("quantity"),
        log_x=read.flag("log_x"),
        log_y=read.flag("log_y"),
        minor_grid=read.flag("minor_grid"),
        title=title or None,
        band_opacity=float(opacity if opacity is not None else 0.18),
        mark_range_limits=read.flag("mark_range_limits"),
        probe_size=read.number("probe_size", 0.0, open_low=True),
        font_size=int(font_size if font_size is not None else 13),
        styles=styles_for_plot(style_overrides or {}, refs) or None,
    )
    return curve, plot, read.messages


# ----------------------------------------------------------------------
# Price indices
# ----------------------------------------------------------------------


def _index(
    choice: str, rate_percent: float, file_rates: Mapping[Any, float] | None
) -> tuple[str, PriceIndex]:
    """Display name and index of a price index choice."""
    if choice == "constant":
        rate = rate_percent / 100.0
        first, last = CONSTANT_INDEX_YEARS
        return PRICE_INDEX_NAMES["constant"], PriceIndex(
            dict.fromkeys(range(first, last + 1), rate)
        )
    if choice == "file" and file_rates:
        return PRICE_INDEX_NAMES["file"], PriceIndex(file_rates)
    return PRICE_INDEX_NAMES["default"], PriceIndex.default()


def build_price_indices(
    values: Mapping[str, Any],
    file_rates: Mapping[Any, float] | None,
    *,
    reader: _Reader | None = None,
) -> tuple[PriceIndex, dict[str, PriceIndex]]:
    """Price index of the adjustment and the indices of the preview.

    :param values: Control values ``price_index``, ``compare_index`` and
        ``constant_rate_percent`` (rate in % per year).
    :param file_rates: Rates of an uploaded index ``{year: rate}`` (keys
        may be text); a ``"file"`` choice without rates uses the packaged
        index.
    :param reader: Collects messages about invalid values (internal).
    :return: The index used for the adjustment and the indices to show by
        display name: the used one first, then the comparison index if one
        is chosen and differs.
    """
    read = reader or _Reader(values)
    rate = read.number("constant_rate_percent", -100.0, open_low=True)
    rate = float(CONTROLS["constant_rate_percent"] if rate is None else rate)
    choice = read.choice("price_index")
    compare = read.choice("compare_index")
    if "file" in (choice, compare) and not file_rates:
        read.messages.append(
            "Price index: no index file is loaded; "
            f"'{PRICE_INDEX_NAMES['default']}' is used in its place."
        )
    name, used = _index(choice, rate, file_rates)
    named = {name: used}
    if compare != "none":
        other_name, other = _index(compare, rate, file_rates)
        named.setdefault(other_name, other)
    return used, named


def comparison_index(
    values: Mapping[str, Any], file_rates: Mapping[Any, float] | None
) -> PriceIndex | None:
    """Comparison index chosen in the controls, or None.

    :param values: Control values.
    :param file_rates: Rates of an uploaded index.
    :return: The comparison index, or None for ``"none"``.
    """
    used, named = build_price_indices(values, file_rates)
    others = [index for index in named.values() if index is not used]
    return others[0] if others else None


def read_price_index_upload(
    filename: str, content_base64: str | None
) -> tuple[dict[str, float] | None, str]:
    """Read an uploaded price index (CSV or XLSX) for a browser store.

    :param filename: Name of the file; ``.csv`` or ``.xlsx``.
    :param content_base64: Content as sent by ``dcc.Upload``.
    :return: Rates ``{"<year>": rate}`` (year as text, as a JSON store keeps
        it) or None, and a message. Never raises.
    """
    name = Path(filename or "").name
    suffix = Path(name).suffix.lower()
    if suffix not in (".csv", ".xlsx"):
        return None, f"'{name}' is not a .csv or .xlsx file."
    try:
        data = _decode_upload(content_base64)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / f"index{suffix}"
            path.write_bytes(data)
            index = PriceIndex.from_file(path)
    except Exception as error:  # noqa: BLE001 - shown to the user
        logger.info("Price index upload '%s' rejected: %s", name, error)
        return None, f"'{name}' could not be read as a price index: {error}"
    if not index.rates:
        return None, f"'{name}' holds no rates."
    rates = {str(year): float(rate) for year, rate in sorted(index.rates.items())}
    return rates, (
        f"Read rates for {min(index.rates)} to {max(index.rates)} from '{name}'."
    )


def _factor_range(years: Sequence[int], target_year: int, index: PriceIndex) -> str:
    """``"<low> to <high>"`` of the price factors to the target year."""
    factors = [index.factor(year, target_year) for year in years]
    return f"{min(factors):.4g} to {max(factors):.4g}"


def price_factor_summary(
    functions: Sequence[CostFunction],
    curve_settings: CurveSettings,
    compare: PriceIndex | None,
) -> str:
    """Note on the price adjustment of the selection.

    :param functions: Selected functions.
    :param curve_settings: Settings with ``target_year`` and ``price_index``.
    :param compare: Comparison index, or None.
    :return: Price years of the selection and the range of the factors
        applied (and of the comparison index), as one or two sentences.
    """
    if not functions:
        return "No function selected."
    # a CostFunction always has a price year (the investment year by default)
    years = sorted({int(f.price_year or f.investment_year) for f in functions})
    parts = [f"Price years of the selection: {', '.join(map(str, years))}."]
    target = curve_settings.target_year
    if target is None:
        parts.append("Prices are not adjusted; each function keeps its price year.")
        return " ".join(parts)
    index = curve_settings.price_index or PriceIndex.default()
    parts.append(f"Factors to {target} prices: {_factor_range(years, target, index)}.")
    if compare is not None:
        parts.append(
            f"With the comparison index: {_factor_range(years, target, compare)}."
        )
    return " ".join(parts)


# ----------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------


def _none_for_missing(frame: pd.DataFrame) -> pd.DataFrame:
    """Frame with None instead of NaN, numbers kept as numbers."""
    result = frame.astype(object)
    return result.where(pd.notna(result), None)


def _g(value: float) -> str:
    """Number with 4 significant digits."""
    return f"{value:.4g}"


def form_text(form: CostForm | None) -> str | None:
    """Short description of a form, e.g. ``power_law: offset = 0, ...``.

    :param form: Form, or None.
    :return: Text, or None without a form.
    """
    if form is None:
        return None
    data = form.to_dict()
    if data.get("kind") == "piecewise_linear":
        points = ", ".join(
            f"({_g(s)}, {_g(v)})" for s, v in zip(data["sizes"], data["values"])
        )
        return f"piecewise_linear: {points}"
    return f"{form.kind}: {_parameter_text(form)}"


def _parameter_text(form: CostForm) -> str:
    """Parameters of a form as ``name = value`` pairs."""
    data = form.to_dict()
    if data.get("kind") == "piecewise_linear":
        return ", ".join(
            f"({_g(s)}, {_g(v)})" for s, v in zip(data["sizes"], data["values"])
        )
    return ", ".join(
        f"{name} = {_g(value)}" for name, value in form.parameters().items()
    )


def _with_origin(table: pd.DataFrame, origins: Sequence[str] | None) -> pd.DataFrame:
    """Table with a first column ``Origin`` if ``origins`` is given."""
    if origins is not None:
        table.insert(0, "Origin", list(origins))
    return table


def details_table(
    functions: Iterable[CostFunction], origins: Sequence[str] | None = None
) -> pd.DataFrame:
    """Data of the selected functions for the details tab.

    :param functions: Cost functions.
    :param origins: Display text of the origin of each function; adds a
        first column ``Origin``.
    :return: One row per function with the columns :data:`DETAILS_COLUMNS`
        (after ``Origin``); numbers stay numbers, missing values are None.
    """
    rows = []
    for f in functions:
        rows.append(
            {
                "Function": function_label(f),
                "Technology type": f.technology_type.label(),
                "Form": f.form.kind,
                "Parameters": _parameter_text(f.form),
                "Cost basis": f.cost_basis.value,
                "Size min": float(f.size_min),
                "Size max": float(f.size_max),
                "Size unit": f.size_unit,
                "Currency": currency_label(f.currency),
                "Price year": f.price_year,
                "Installation included": bool(f.installation_included),
                "Installation share": form_text(f.installation_share),
                "Fixed O&M": form_text(f.fixed_om),
                "Lifetime in a": f.lifetime_a,
                "Tax rate": float(f.tax_rate),
                "Uncertainty lower": float(f.uncertainty_lower),
                "Uncertainty upper": float(f.uncertainty_upper),
            }
        )
    table = pd.DataFrame(rows, columns=DETAILS_COLUMNS)
    return _none_for_missing(_with_origin(table, origins))


def _common(values: Iterable[str]) -> str | None:
    """The value shared by all entries, or None."""
    unique = set(values)
    return unique.pop() if len(unique) == 1 else None


def probe_columns(functions: Sequence[CostFunction]) -> dict[str, str]:
    """Display headers of the probe table by column of ``viz.probe``.

    :param functions: Functions of the table; currency and size unit go
        into the headers where all functions share them.
    :return: Header by source column.
    """
    currency = currency_label(_common(f.currency for f in functions) or "currency")
    unit = _common(f.size_unit for f in functions) or "size unit"
    return {
        "size": "Size",
        "size_unit": "Size unit",
        "specific": f"Specific cost in {currency}/{unit}",
        "absolute": f"Investment cost in {currency}",
        "specific_low": f"Lower band in {currency}/{unit}",
        "specific_high": f"Upper band in {currency}/{unit}",
        "fixed_om_specific": f"Fixed O&M in {currency}/({unit}·a)",
    }


def probe_table(
    functions: Iterable[CostFunction],
    size: Any,
    settings: CurveSettings | None,
    origins: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Cost of the selected functions at one size, ready for display.

    :param functions: Cost functions; each is evaluated in its own size
        unit.
    :param size: Size in the size unit of the functions; text with a
        decimal comma is accepted.
    :param settings: Curve settings (flags, prices, uncertainty).
    :param origins: Display text of the origin of each function; adds a
        first column ``Origin``.
    :return: One row per function with ``Function``, the columns of
        :func:`probe_columns` and ``Size range`` (``"inside"``,
        ``"outside, limit value used"`` or ``"outside, extrapolated"``);
        numbers stay numbers, missing values are None. Empty if ``size`` is
        not a positive number.
    """
    functions = list(functions)
    settings = settings or CurveSettings()
    headers = probe_columns(functions)
    columns = [
        *(["Origin"] if origins is not None else []),
        "Function",
        *headers.values(),
        "Size range",
    ]
    try:
        value = _number(size)
    except (TypeError, ValueError):
        value = None
    if value is None or value <= 0 or not functions:
        return pd.DataFrame(columns=columns)
    frame = probe(functions, value, settings)
    table = frame[list(headers)].rename(columns=headers)
    table.insert(0, "Function", [function_label(f) for f in functions])
    outside = (
        "outside, extrapolated" if settings.extrapolate else "outside, limit value used"
    )
    table["Size range"] = [
        outside if flag else "inside" for flag in frame["extrapolated"]
    ]
    return _none_for_missing(_with_origin(table, origins)[columns])


# ----------------------------------------------------------------------
# Curve styles
# ----------------------------------------------------------------------


def _style_lookup(
    overrides: Mapping[str, Mapping[str, Any]], ref: FunctionRef
) -> dict[str, Any]:
    """Override of a function: by key (version 1 sessions), then by ref."""
    by_key = overrides.get(json.dumps(_key_list(ref.key)), {})
    return {**by_key, **overrides.get(_store_key(ref), {})}


def style_table(
    items: Sequence[tuple[FunctionRef, CostFunction]],
    overrides: Mapping[str, Mapping[str, Any]],
    origin_labels: Mapping[str, str] | None = None,
) -> list[dict]:
    """Rows of the curve style table.

    :param items: Selected references and functions in plot order.
    :param overrides: Style overrides of :func:`apply_style_edit`.
    :param origin_labels: Display text by origin name.
    :return: One row per function with ``ref`` (list), ``origin`` (display
        text), ``Function``, ``label`` (override or empty), ``color``,
        ``dash``, ``width`` in px and ``hidden``.
    """
    labels = origin_labels or {}
    defaults = style_sequence([function for _, function in items])
    rows = []
    for (ref, function), default in zip(items, defaults):
        own = _style_lookup(overrides, ref)
        style = {**default, **own}
        rows.append(
            {
                "ref": ref_to_list(ref),
                "origin": labels.get(ref.origin, ref.origin),
                "Function": function_label(function),
                "label": str(own.get("label", "")),
                "color": style["color"],
                "dash": style["dash"],
                "width": float(style.get("width", 2.0)),
                "hidden": bool(style.get("hidden", False)),
            }
        )
    return rows


def _style_value(field: str, value: Any) -> tuple[bool, Any]:
    """Whether a style value is valid, and its cleaned form."""
    if field == "label":
        return isinstance(value, str | type(None)), str(value or "").strip()
    if field == "color":
        valid = isinstance(value, str) and bool(_COLOR.match(value.strip()))
        return valid, value.strip() if valid else None
    if field == "dash":
        return value in DASH_NAMES, value
    if field == "width":
        try:
            width = _number(value)
        except (TypeError, ValueError):
            return False, None
        low, high = STYLE_WIDTH_RANGE
        return width is not None and low <= width <= high, width
    if field == "hidden":
        flag = _flag(value)
        return flag is not None, flag
    return False, None


def apply_style_edit(
    overrides: Mapping[str, Mapping[str, Any]],
    ref: Sequence[Any],
    field: str,
    value: Any,
) -> dict[str, dict[str, Any]]:
    """Overrides after one edit in the curve style table.

    :param overrides: Current overrides (not changed); keys are JSON texts
        of :func:`ref_to_list`.
    :param ref: Function reference as ``[origin, technology, source,
        investment_year]``.
    :param field: ``label``, ``color`` (``#rrggbb``), ``dash`` (one of
        :data:`DASH_NAMES`), ``width`` (px, :data:`STYLE_WIDTH_RANGE`) or
        ``hidden``.
    :param value: New value; an empty label removes the label override.
    :return: New overrides; an invalid reference, field or value leaves them
        unchanged.
    """
    result = {name: dict(style) for name, style in overrides.items()}
    try:
        target = ref_from_list(ref)
    except (TypeError, ValueError):
        return result
    store_key = _store_key(target)
    valid, cleaned = _style_value(field, value)
    if not valid:
        return result
    style = result.setdefault(store_key, {})
    if field == "label" and not cleaned:
        style.pop("label", None)
        # a label stored by key (version 1 session) would show through
        by_key = json.dumps(_key_list(target.key))
        result.get(by_key, {}).pop("label", None)
        if by_key in result and not result[by_key]:
            del result[by_key]
    else:
        style[field] = cleaned
    if not style:
        del result[store_key]
    return result


def _style_target(text: str) -> FunctionRef | CostFunctionKey | None:
    """Reference (or key, from a version 1 session) of a style store key."""
    try:
        value = json.loads(text)
    except ValueError:
        return None
    if isinstance(value, list) and len(value) == 3:
        try:
            technology, source, year = value
            return CostFunctionKey(str(technology), str(source), int(year))
        except (TypeError, ValueError):
            return None
    try:
        return ref_from_list(value)
    except (TypeError, ValueError):
        return None


def styles_for_plot(
    overrides: Mapping[str, Mapping[str, Any]],
    refs: Iterable[FunctionRef] | None = None,
) -> dict[FunctionRef | CostFunctionKey, dict[str, Any]]:
    """Style overrides for ``PlotSettings.styles``.

    :param overrides: Overrides of :func:`apply_style_edit`; keys of a
        version 1 session (function keys) apply to every origin.
    :param refs: References of the functions that can be drawn; overrides
        of other functions (e.g. of a removed origin) are left out. None
        keeps all.
    :return: Overrides by ``FunctionRef`` or ``CostFunctionKey``;
        unreadable keys are skipped.
    """
    known = None if refs is None else set(refs)
    keys = None if known is None else {ref.key for ref in known}
    result: dict[FunctionRef | CostFunctionKey, dict[str, Any]] = {}
    for text, style in overrides.items():
        target = _style_target(text)
        if target is None:
            continue
        if isinstance(target, FunctionRef):
            if known is not None and target not in known:
                continue
        elif keys is not None and target not in keys:
            continue
        result[target] = dict(style)
    return result


# ----------------------------------------------------------------------
# Fit and calibration
# ----------------------------------------------------------------------


def _parse_line(line: str) -> list[str]:
    """Tokens of one pasted line."""
    tokens = [t for t in re.split(r"\s*[;\t]\s*|\s+", line.strip()) if t]
    if len(tokens) == 1 and "," in tokens[0]:
        tokens = [t for t in tokens[0].split(",") if t]
    return [t.rstrip(",") for t in tokens if t.rstrip(",")]


def _empty_points(message: str) -> tuple[np.ndarray, np.ndarray, str]:
    return np.empty(0), np.empty(0), message


def parse_points(text: str | None) -> tuple[np.ndarray, np.ndarray, str | None]:
    """Read pasted ``size cost`` pairs.

    One pair per line, separated by a semicolon, a tab, spaces or (if
    nothing else separates them) a comma; numbers may use a decimal comma.
    Blank lines and a header in the first non-blank line are skipped.

    :param text: Pasted text.
    :return: Sizes, costs and None; or two empty arrays and a message for
        the user if the text cannot be used.
    """
    sizes: list[float] = []
    costs: list[float] = []
    first = True
    for number, line in enumerate((text or "").splitlines(), start=1):
        if not line.strip():
            continue
        tokens = _parse_line(line)
        try:
            values = [float(t.replace(",", ".")) for t in tokens]
        except ValueError:
            if first:
                first = False
                continue
            return _empty_points(f"Line {number} is not two numbers: '{line.strip()}'.")
        first = False
        if len(values) != 2:
            return _empty_points(
                f"Line {number} needs a size and a cost, got {len(values)} values."
            )
        size, cost = values
        if not (math.isfinite(size) and math.isfinite(cost)):
            return _empty_points(f"Line {number} holds a value that is not finite.")
        if size <= 0:
            return _empty_points(
                f"Sizes must be positive; line {number} has the size {size:g}."
            )
        sizes.append(size)
        costs.append(cost)
    if not sizes:
        return _empty_points("Paste one size and one cost per line.")
    return np.array(sizes), np.array(costs), None


def _cost_unit(currency: str, size_unit: str, cost_basis: str) -> str:
    """Unit of fitted costs, e.g. ``€/kW`` or ``€``."""
    symbol = currency_label(currency)
    return f"{symbol}/{size_unit}" if cost_basis == "specific" and size_unit else symbol


def _fit_report(message: str, **fields: Any) -> dict[str, Any]:
    report: dict[str, Any] = {
        "rmse": None,
        "r_squared": None,
        "n_points": 0,
        "message": message,
        "sizes": [],
        "costs": [],
        "form": None,
        "size_unit": "",
        "cost_unit": "",
    }
    report.update(fields)
    return report


def run_fit(
    text: str | None, kind: str, cost_basis: str, meta: Mapping[str, Any]
) -> tuple[dict | None, dict]:
    """Fit a form to pasted points and build a session function from it.

    :param text: Pasted points, see :func:`parse_points`.
    :param kind: Form kind, one of :data:`FIT_KINDS`; ``"polynomial"`` uses
        degree 2, ``"piecewise_linear"`` the data sizes as nodes.
    :param cost_basis: ``"specific"`` (cost per size unit) or
        ``"absolute"``.
    :param meta: ``technology``, ``technology_type``, ``size_unit``,
        ``investment_year``, ``currency`` and optionally ``price_year``
        (default: the investment year).
    :return: Store value of the new function (source
        :data:`FITTED_SOURCE`, size range from the smallest to the largest
        data size) or None, and a report with ``rmse`` and ``r_squared``
        (None where undefined), ``n_points``, ``message``, ``sizes``,
        ``costs``, ``form`` (dict), ``size_unit`` and ``cost_unit``. Never
        raises.
    """
    sizes, costs, problem = parse_points(text)
    if problem is not None:
        return None, _fit_report(problem)
    if kind not in FIT_KINDS:
        return None, _fit_report(f"Unknown form '{kind}'.")
    size_unit = str(meta.get("size_unit") or "").strip()
    currency = str(meta.get("currency") or "EUR").strip()
    cost_unit = _cost_unit(currency, size_unit, cost_basis)
    data = {"sizes": sizes.tolist(), "costs": costs.tolist()}
    years: dict[str, int | None] = {}
    for field, label in (("investment_year", "year"), ("price_year", "price year")):
        try:
            number = _number(meta.get(field))
        except (TypeError, ValueError):
            number = float("nan")
        if number is None and field == "price_year":
            years[field] = None
        elif number is None or not float(number).is_integer():
            return None, _fit_report(
                f"Enter the {label} as a whole number, e.g. 2025.",
                size_unit=size_unit,
                cost_unit=cost_unit,
                **data,
            )
        else:
            years[field] = int(number)
    try:
        options: dict[str, Any] = {}
        if kind == "polynomial":
            options["degree"] = 2
        elif kind == "piecewise_linear":
            options["nodes"] = np.unique(sizes).tolist()
        result = fit_cost_form(sizes, costs, kind, **options)
        function = CostFunction(
            technology=str(meta.get("technology") or "").strip() or "fitted function",
            source=FITTED_SOURCE,
            technology_type=TechnologyType.from_string(
                str(meta.get("technology_type") or "")
            ),
            size_unit=size_unit,
            investment_year=cast(int, years["investment_year"]),
            size_min=float(sizes.min()),
            size_max=float(sizes.max()),
            form=result.form,
            cost_basis=CostBasis(cost_basis),
            currency=currency,
            price_year=years["price_year"],
        )
    except (ValueError, TypeError, RuntimeError) as error:
        return None, _fit_report(
            f"The fit failed: {error}", size_unit=size_unit, cost_unit=cost_unit, **data
        )
    r_squared = float(result.r_squared)
    r2_text = "undefined" if math.isnan(r_squared) else f"{r_squared:.4f}"
    message = (
        f"Fitted {kind} form with {_parameter_text(result.form)}; "
        f"RMSE {_g(result.rmse)} {cost_unit}, R² = {r2_text}."
    )
    report = _fit_report(
        message,
        rmse=float(result.rmse),
        r_squared=None if math.isnan(r_squared) else r_squared,
        n_points=int(result.n_points),
        form=_jsonable(result.form.to_dict()),
        size_unit=size_unit,
        cost_unit=cost_unit,
        **data,
    )
    return function_to_dict(function), report


def fit_figure(report: Mapping[str, Any]) -> Any:
    """Figure of a fit report: the data points and the fitted form.

    :param report: Report of :func:`run_fit` with a form.
    :return: Plotly figure from ``viz.plot_fit``.
    :raises ValueError: If the report has no form.
    """
    if not report.get("form"):
        raise ValueError("The report holds no fitted form.")
    form = form_from_dict(report["form"])
    sizes = np.asarray(report["sizes"], dtype=float)
    costs = np.asarray(report["costs"], dtype=float)
    r_squared = report.get("r_squared")
    result = FitResult(
        form=form,
        residuals=costs - np.asarray(form.evaluate(sizes), dtype=float),
        rmse=float(report.get("rmse") or 0.0),
        r_squared=float("nan") if r_squared is None else float(r_squared),
        n_points=int(report.get("n_points") or sizes.size),
        success=True,
        message="",
    )
    return plot_fit(
        sizes,
        costs,
        result,
        size_unit=str(report.get("size_unit") or ""),
        cost_unit=str(report.get("cost_unit") or ""),
    )


def run_calibration(
    function_dict: Mapping[str, Any], size: Any, cost: Any, method: str
) -> tuple[dict | None, str]:
    """Calibrate a function to one point and build a session function.

    :param function_dict: Store value of the function to calibrate.
    :param size: Size in the size unit of the function (> 0); text with a
        decimal comma is accepted.
    :param cost: Observed cost, see ``calibrate_to_point`` for the basis per
        method.
    :param method: One of :data:`CALIBRATION_METHODS`.
    :return: Store value of the calibrated function (source
        :data:`CALIBRATED_SOURCE`) or None, and a message. Never raises.
    """
    try:
        original = function_from_dict(function_dict)
        size_value = _number(size)
        cost_value = _number(cost)
        if size_value is None or cost_value is None:
            return None, "Enter a size and a cost."
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            calibrated = calibrate_to_point(original, (size_value, cost_value), method)
        result = replace(calibrated, source=CALIBRATED_SOURCE)
    except Exception as error:  # noqa: BLE001 - shown to the user
        return None, f"The calibration failed: {error}"
    unit = _cost_unit(original.currency, original.size_unit, original.cost_basis.value)
    message = (
        f"Calibrated '{original.name}' ({method}) to {_g(cost_value)} {unit} "
        f"at {_g(size_value)} {original.size_unit}."
    )
    if any(issubclass(w.category, UserWarning) for w in caught):
        message += " The size is outside the size range of the function."
    return function_to_dict(result), message


# ----------------------------------------------------------------------
# Session file
# ----------------------------------------------------------------------


def session_to_json(
    rows: Sequence[Mapping[str, Any]],
    controls: Mapping[str, Any],
    styles: Mapping[str, Mapping[str, Any]],
    extra: Sequence[Mapping[str, Any]],
    origins: Sequence[str],
) -> str:
    """Session file text (version 2).

    :param rows: Selection rows.
    :param controls: Control values by id.
    :param styles: Curve style overrides.
    :param extra: Entries ``{"origin", "label", "function"}`` of the
        functions the user added (files, fitted, calibrated).
    :param origins: Names of the ticked catalog origins.
    :return: JSON text.
    """
    return json.dumps(
        {
            "format": _SESSION_FORMAT,
            "version": _SESSION_VERSION,
            "rows": list(rows),
            "controls": dict(controls),
            "styles": dict(styles),
            "functions": list(extra),
            "origins": list(origins),
        },
        default=_json_default,
        ensure_ascii=False,
        indent=1,
    )


def _defaults() -> tuple[list[dict], dict, dict, list[dict], list[str]]:
    return [empty_row()], dict(CONTROLS), {}, [], []


def _readable_entry(entry: Any) -> bool:
    """Whether an entry of the store ``extra`` can be used."""
    if not isinstance(entry, Mapping):
        return False
    origin, label = entry.get("origin"), entry.get("label")
    if not (isinstance(origin, str) and isinstance(label, str)):
        return False
    if origin != SESSION_ORIGIN and not origin.startswith(FILE_PREFIX):
        return False
    try:
        function_from_dict(entry.get("function"))  # type: ignore[arg-type]
    except Exception:  # noqa: BLE001 - counted in the message
        return False
    return True


def session_from_json(
    text: str | None,
) -> tuple[list[dict], dict, dict, list[dict], list[str], str | None]:
    """Read a session file of version 1 or 2.

    A version 1 file has no origins: its functions become functions of
    :data:`SESSION_ORIGIN`, its rows and style keys apply to every origin
    (rows without an origin field, styles by function key) and the ticked
    catalog origins are those of ``default_origins("auto")``.

    :param text: Text of :func:`session_to_json`.
    :return: Rows, controls (defaults completed, unknown ids dropped),
        style overrides, entries of the store ``extra``, names of the
        catalog origins and a message (None if everything was read). Text
        that is no session gives the defaults (no origins) and a message;
        unreadable functions are left out and counted in the message.
    """
    try:
        data = json.loads(text or "")
    except ValueError:
        return (*_defaults(), "The file is not a session file (no JSON).")
    if not isinstance(data, dict) or data.get("format") != _SESSION_FORMAT:
        return (*_defaults(), "The file is not a session file of this explorer.")
    version = data.get("version")
    if version not in (1, _SESSION_VERSION):
        return (
            *_defaults(),
            f"Session files of version {version!r} cannot be read; "
            f"this explorer reads versions 1 and {_SESSION_VERSION}.",
        )
    rows = data.get("rows", [])
    controls = data.get("controls", {})
    styles = data.get("styles", {})
    functions = data.get("functions", [])
    origins = data.get("origins", [])
    if not (
        isinstance(rows, list)
        and all(isinstance(row, dict) for row in rows)
        and isinstance(controls, dict)
        and isinstance(styles, dict)
        and all(isinstance(style, dict) for style in styles.values())
        and isinstance(functions, list)
        and isinstance(origins, list)
    ):
        return (*_defaults(), "The session file is damaged.")
    if version == 1:
        functions = [
            {"origin": SESSION_ORIGIN, "label": SESSION_LABEL, "function": entry}
            for entry in functions
        ]
    clean_rows = [{field: row.get(field) for field in ROW_FIELDS} for row in rows]
    merged = {**CONTROLS, **{k: v for k, v in controls.items() if k in CONTROLS}}
    readable = [
        entry for entry in functions[:MAX_SESSION_FUNCTIONS] if _readable_entry(entry)
    ]
    surplus = max(0, len(functions) - MAX_SESSION_FUNCTIONS)
    unreadable = len(functions) - surplus - len(readable)
    parts = []
    if unreadable:
        parts.append(
            f"Functions that could not be read and were left out: {unreadable}."
        )
    if surplus:
        parts.append(
            f"Functions beyond the limit of {MAX_SESSION_FUNCTIONS} per session "
            f"that were left out: {surplus}."
        )
    clean_styles = {}
    dropped_styles = 0
    for key, style in styles.items():
        kept = {}
        for field, value in style.items():
            valid, cleaned = _style_value(field, value)
            if valid:
                kept[field] = cleaned
            else:
                dropped_styles += 1
        if kept:
            clean_styles[key] = kept
    if dropped_styles:
        parts.append(
            f"Curve style values that were invalid and left out: {dropped_styles}."
        )
    if version == 1:
        chosen = default_origins("auto")
    else:
        chosen = [name for name in CATALOG_ORIGINS if name in origins]
    message = " ".join(parts) or None
    return clean_rows or [empty_row()], merged, clean_styles, readable, chosen, message


# ----------------------------------------------------------------------
# Downloads
# ----------------------------------------------------------------------


def csv_download(
    curves: Sequence[Any], origin_labels: Mapping[str, str] | None = None
) -> str:
    """CSV text of curves.

    :param curves: Curves of ``viz.compute_curves``.
    :param origin_labels: Display text by origin name, written to the
        column ``origin`` in place of the name.
    :return: ``;``-separated text with a header row (first column
        ``origin``), numbers with a decimal point; the callback adds a byte
        order mark for spreadsheet programs.
    """
    frame = curves_to_frame(curves)
    if origin_labels:
        frame["origin"] = [
            origin_labels.get(name, name) for name in frame["origin"].tolist()
        ]
    return frame.to_csv(sep=";", index=False, decimal=".", lineterminator="\n")


def attribution_text(attribution: Mapping[str, str]) -> str:
    """One sentence of attribution and license of a data origin.

    :param attribution: ``attribution`` (or ``title``) and ``license``.
    :return: e.g. ``"<attribution> License: CC-BY-4.0."``.
    """
    text = str(attribution.get("attribution") or attribution.get("title") or "")
    if attribution.get("license"):
        text = f"{text} License: {attribution['license']}.".strip()
    return text


def excel_download(
    functions: Sequence[CostFunction],
    curve_settings: CurveSettings,
    origins: Sequence[str] | None = None,
    attribution: Mapping[str, Mapping[str, str]] | None = None,
) -> tuple[bytes | None, str]:
    """Excel workbook with live formulas of the selected functions.

    :param functions: Selected functions.
    :param curve_settings: Settings whose target year, price index,
        quantiles, distribution, output mode and flags are passed on.
    :param origins: Display text of the origin of each function; written
        to the column ``origin`` and appended to the function names.
    :param attribution: Attribution (``attribution``, ``license``) by
        origin display text, written to the ``README`` sheet.
    :return: Content of the ``.xlsx`` file or None, and a message. Never
        raises for invalid input (no functions, target year outside the
        price index, the same key twice without origins).
    """
    texts = {
        label: attribution_text(info) for label, info in (attribution or {}).items()
    }
    try:
        data = workbook_bytes(
            list(functions),
            target_year=curve_settings.target_year,
            price_index=curve_settings.price_index,
            quantiles=tuple(curve_settings.quantiles),
            distribution=curve_settings.distribution,
            output_mode=curve_settings.output_mode,
            include_installation=curve_settings.include_installation,
            include_tax=curve_settings.include_tax,
            attribution=texts or None,
            origins=None if origins is None else list(origins),
        )
    except ValueError as error:
        return None, f"The workbook could not be built: {error}"
    return data, f"Workbook with {len(functions)} cost functions."
