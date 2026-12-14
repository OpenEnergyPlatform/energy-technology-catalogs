"""Line styles of cost functions in plots.

Colour carries the technology type, the dash pattern tells functions of one
type apart. The eight hues are assigned in a fixed order and are chosen to
stay distinguishable with the common colour vision deficiencies; a ninth
technology type reuses the first hue with the next dash pattern, so that
identity never rests on a generated colour.

SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: MIT

Ported from the Uni Kassel cost function module v3.0.0; the hue per
technology type is kept, the lightness spread within a type is replaced by
dash patterns.
"""

from __future__ import annotations

from collections.abc import Sequence

from energy_technology_catalogs.costs.core import CostFunction, CostFunctionKey


CATEGORICAL: tuple[str, ...] = (
    "#257de0",  # blue
    "#f47230",  # orange
    "#00b894",  # aqua
    "#f2a600",  # yellow
    "#ee7fac",  # magenta
    "#008a17",  # green
    "#6a4ce2",  # violet
    "#ec4647",  # red
)
"""Categorical colours for a light plot background, in their fixed order."""

DASHES: tuple[str, ...] = ("solid", "dash", "dot", "dashdot", "longdash")
"""Plotly dash patterns in the order they are used within one colour."""


def style_sequence(functions: Sequence[CostFunction]) -> list[dict[str, str]]:
    """Assign a colour and a dash pattern to each position of a sequence.

    Technology types take the colours in the order of their first
    appearance; the functions of one type take the dash patterns in their
    order. The result depends only on the order of ``functions``. Functions
    with the same key (loaded from different data origins) get the same
    colour and different dash patterns.

    :param functions: Cost functions in plot order.
    :return: One ``{"color": hex colour, "dash": plotly dash pattern}`` per
        function, in the order of ``functions``.
    """
    type_index: dict[object, int] = {}
    rank_in_type: dict[object, int] = {}
    styles: list[dict[str, str]] = []
    for function in functions:
        kind = function.technology_type
        index = type_index.setdefault(kind, len(type_index))
        rank = rank_in_type.get(kind, 0)
        rank_in_type[kind] = rank + 1
        wraps = index // len(CATEGORICAL)
        styles.append(
            {
                "color": CATEGORICAL[index % len(CATEGORICAL)],
                "dash": DASHES[(rank + wraps) % len(DASHES)],
            }
        )
    return styles


def assign_styles(
    functions: Sequence[CostFunction],
) -> dict[CostFunctionKey, dict[str, str]]:
    """Assign a colour and a dash pattern to each cost function by key.

    The styles of :func:`style_sequence` for functions with distinct keys.
    A key that occurs again is skipped and keeps its first style; use
    :func:`style_sequence` for functions that share a key.

    :param functions: Cost functions in plot order.
    :return: ``{"color": hex colour, "dash": plotly dash pattern}`` by key.
    """
    unique: dict[CostFunctionKey, CostFunction] = {}
    for function in functions:
        unique.setdefault(function.key, function)
    return dict(zip(unique, style_sequence(list(unique.values()))))


def rgba(hex_color: str, alpha: float) -> str:
    """Convert a hex colour to a CSS ``rgba()`` string.

    :param hex_color: Colour as ``#rrggbb``.
    :param alpha: Opacity from 0 to 1.
    :return: ``rgba(r,g,b,alpha)``.
    :raises ValueError: If ``hex_color`` is not of the form ``#rrggbb``.
    """
    value = hex_color.lstrip("#")
    if len(value) != 6:
        raise ValueError(f"Expected a colour like '#1f77b4', got '{hex_color}'.")
    red, green, blue = (int(value[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({red},{green},{blue},{alpha:g})"
