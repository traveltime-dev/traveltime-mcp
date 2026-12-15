"""Fixed palettes for map layers."""

from __future__ import annotations

from bisect import bisect_right

# Sequential colours for ordered layers (site-count bands, census scales),
# highest → lowest. Colour-blind-safe blues.
BAND_COLORS = ["#08519c", "#3182bd", "#6baed6", "#9ecae1", "#c6dbef"]

# Cells a census field has no value for: no coverage, or not published there.
NO_DATA = "#bdbdbd"


def value_bands(values: dict[str, float]) -> list[dict[str, float]]:
    """`values` cut into at most one band per band colour, lowest first. Cut
    on distinct values: area-level fields such as income repeat across many
    cells, and cutting on cell rank would fold them into one band."""
    distinct = sorted(set(values.values()))
    k = min(len(BAND_COLORS), len(distinct))
    cuts = [distinct[j * len(distinct) // k] for j in range(1, k)]
    bands: list[dict[str, float]] = [{} for _ in range(k)]
    for h, v in values.items():
        bands[bisect_right(cuts, v)][h] = v
    return bands


# Near-to-far travel time for a map with one shaded area, or one store's
# rings, and nothing else to tell apart by hue: ColorBrewer's colour-blind-safe
# YlGnBu, reversed so the nearest cells are the deepest.
TIME_RAMP = ["#253494", "#2c7fb8", "#41b6c4", "#7fcdbb", "#c7e9b4", "#ffffcc"]

# Categorical colours for layers that are separate things rather than steps
# of one scale — one catchment per store, territories, scored sites. Okabe–Ito,
# the colour-blind-safe set, less its black and its vermillion. Past six they
# repeat; where layers overlap, their edges' line styles still tell repeats
# apart.
CATEGORY_COLORS = [
    "#0072b2",  # blue
    "#e69f00",  # orange
    "#009e73",  # bluish green
    "#56b4e9",  # sky blue
    "#cc79a7",  # reddish purple
    "#f0e442",  # yellow
]

# Okabe–Ito's vermillion, kept off the palette for the cells every one of
# several coverage networks reaches.
SHARED_COLOR = "#d55e00"

# Pin and line colours. Each stays clear of BAND_COLORS, CATEGORY_COLORS and
# every other: the legend draws a fill and a pin as the same square swatch.
ORIGIN = "#d7301f"
POINT = "#6a51a3"
DEST = "#c51b8a"
FAIR = "#238b45"
CENTRAL = "#2171b5"
ROUTE = "#e6550d"
LINK = "#636363"
POI = "#01665a"
PERSON = "#8c510a"
COMPETITOR = "#262626"
SERVED = "#4575b4"
UNSERVED = "#a50026"
CANDIDATE = "#762a83"
# Each file of points and each network that isn't a competitor's takes the
# next of these; past five they repeat.
PIN_SET = (POINT, "#b2182b", "#1b7837", "#08306b", "#a6761d")

# Cells nobody covers: darker than NO_DATA, since not covered is a finding and
# no data a hole in the census. Drawn quieter, as ground for the rest.
GAP = "#808080"
QUIET_OPACITY = 0.35


# Edge line styles for overlapping layers (template.html draws them), indexed
# by MapLayer.edge. A catchment's rings step through them inner to outer, and
# a palette that has wrapped moves to the next, so two areas sharing a colour
# still differ.
EDGE_STYLES = ("solid", "dashed", "dotted")


def category_color(index: int) -> str:
    return CATEGORY_COLORS[index % len(CATEGORY_COLORS)]


def category_edge(index: int) -> int:
    """Solid while the palette lasts; each time it wraps, the next line style,
    so a repeated colour is still a different edge."""
    return index // len(CATEGORY_COLORS) % len(EDGE_STYLES)


def ring_color(base: str, rank: int, count: int) -> str:
    """The `rank`-th of `count` rings in one hue: the innermost takes `base`,
    each ring out is mixed further toward white, the outermost 60% of the way,
    so one store's rings read as one scale in that store's colour."""
    if count < 2:
        return base
    return _mix(base, "#ffffff", 0.6 * rank / (count - 1))


def lone_ring_color(rank: int, count: int) -> str:
    """The `rank`-th of `count` rings when one store's are the only areas on
    the map: steps along TIME_RAMP, nearest deepest, so each ring is its own
    hue rather than a paler blue. The ramp's two palest steps fade into the
    light basemap, so the outermost ring stops at its mint."""
    stops = TIME_RAMP[:-2]
    if count < 2:
        return stops[0]
    t = rank * (len(stops) - 1) / (count - 1)
    i = min(int(t), len(stops) - 2)
    return _mix(stops[i], stops[i + 1], t - i)


def flatten(color: str, alpha: float) -> str:
    """`color` drawn at `alpha` over white, as one opaque colour: stacked
    copies of it then read as one."""
    return _mix(color, "#ffffff", 1 - alpha)


def _mix(a: str, b: str, share: float) -> str:
    """`a` moved `share` of the way to `b`."""
    pairs = [(int(a[i : i + 2], 16), int(b[i : i + 2], 16)) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * share):02x}" for x, y in pairs)
