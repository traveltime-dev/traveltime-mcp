"""Union, intersection and difference over stored areas, the country the
result is read in, and the per-cell population it carries over."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import h3

from traveltime_mcp.clients.data_api import DataApiClient, Measure, population_basis
from traveltime_mcp.core.area_sets import Combined, Operand, Operation
from traveltime_mcp.core.area_sets import combine as combine_sets
from traveltime_mcp.engine.countries import CountryResolver, place_each
from traveltime_mcp.errors import InputError
from traveltime_mcp.results.records import Area

# An unplaced operand is checked at one of its cells per res-3 cell (about
# 60 km across) it touches, up to this many, so a list spanning a border is
# caught without a lookup per cell.
_CHECKED = 8

_EMPTY = {
    "intersection": "The areas don't overlap: `union` keeps both, or build them with a longer "
    "budget (e.g. `isochrone` with larger `bands_minutes`) so they meet.",
    "difference": "The later areas cover all of the first: subtract smaller areas, or use "
    "`intersection` for the ground they share.",
    "union": "Every operand held no cells: pass areas that hold some.",
}


@dataclass(frozen=True)
class CombinedArea:
    """The combination and its country. `country` is None when nothing placed
    it, or when `stray` names the operand (label, the country it was tested
    against, where it lies) whose cells fell outside the one the others gave.
    `unsure` lists the operands some of whose cells couldn't be placed, the
    country kept."""

    combined: Combined
    country: str | None
    stray: tuple[str, str, str] | None = None
    unsure: list[str] = field(default_factory=list)
    cell_population: dict[str, int] | None = None
    cell_population_measure: Measure | None = None
    cell_population_basis: str | None = None


def _spread(cells: Mapping[str, int | None]) -> list[tuple[float, float]]:
    picked: dict[str, str] = {}
    for cell in cells:
        key = h3.cell_to_parent(cell, 3) if h3.get_resolution(cell) > 3 else cell
        picked.setdefault(key, cell)
        if len(picked) == _CHECKED:
            break
    return [h3.cell_to_latlng(c) for c in picked.values()]


def _carried(
    combined: Combined, areas: list[Area]
) -> tuple[dict[str, int], Measure | None, str | None] | None:
    """The operands' per-cell population and its measure, when every result
    cell comes from an operand holding it at the result's own grid, on one
    measure. A refined cell has no figure of its own, a partly carried table
    would read as zeros where it is only missing, and a census-and-modelled one
    totals two measures as one."""
    covered: set[str] = set()
    people: dict[str, int] = {}
    measures: set[Measure | None] = set()
    captions: set[str | None] = set()
    for area in areas:
        if area.cell_population is None or area.resolution != combined.resolution:
            continue
        covered |= area.cells.keys()
        people.update(area.cell_population)
        if not area.cells.keys().isdisjoint(combined.cells):
            measures.add(area.cell_population_measure)
            captions.add(area.cell_population_basis)
    if not covered.issuperset(combined.cells) or len(measures) > 1:
        return None
    measure = next(iter(measures), None)
    # Census tables from different tools or countries are still the census.
    caption = captions.pop() if len(captions) == 1 else population_basis(measure) if measure else None
    return {h: people[h] for h in combined.cells if h in people}, measure, caption


async def combine(
    data_api: DataApiClient,
    resolver: CountryResolver,
    operation: Operation,
    areas: list[tuple[str, Area]],
    *,
    cells: list[str] | None = None,
    cells_label: str = "`cells`",
    country: str | None = None,
) -> CombinedArea:
    """Combine `areas` (by label) and a raw `cells` list, taken as one more
    operand. The areas' own country outranks `country`; a cell list alone
    takes `country`, else the country its first cell is placed in."""
    operands = [Operand(label, area.cells) for label, area in areas]
    if cells:
        operands.append(Operand(cells_label, dict.fromkeys(cells)))
    if not operands:
        raise InputError("Pass `area_ids`, `cells` or `file`.")
    # One operand is only meaningful as a cell list being stored.
    if len(operands) == 1 and areas:
        raise InputError(
            f"`{operation}` needs at least two operands: pass more `area_ids`, `cells` or `file`."
        )
    combined = combine_sets(operation, operands)
    if not combined.cells:
        raise InputError(
            f'`operation="{operation}"` left the result empty, so nothing was stored. {_EMPTY[operation]}'
        )
    held = {label: area.country for label, area in areas if area.country}
    if len(countries := sorted(set(held.values()))) > 1:
        raise InputError(
            f"The areas are stored in {' and '.join(countries)}: every stored id in one call must "
            "come from the same country."
        )
    stored = countries[0] if countries else None
    code = (stored or country or "").upper() or None
    if code is None:
        [first_cell] = await place_each(data_api, resolver, [h3.cell_to_latlng(next(iter(combined.cells)))])
        code = first_cell if isinstance(first_cell, str) else None
    # One country, from a stored operand or one probed cell, would otherwise tag
    # an operand stored without one (cells in another served country) and have
    # its cells read there as zeros. A country the caller named for unplaced
    # operands is theirs to choose. An intersection lies inside every operand,
    # so none adds ground another has not.
    stray, unsure = None, []
    if code and (stored or not country) and operation != "intersection":
        contributing = operands if operation == "union" else operands[:1]
        for op in contributing:
            if op.label in held:
                continue
            placed = await place_each(data_api, resolver, _spread(op.cells))
            elsewhere = next((c for c in placed if isinstance(c, str) and c != code), None)
            if elsewhere:
                stray, code = (op.label, code, elsewhere), None
                break
            # An unplaced cell is no evidence the cells are elsewhere.
            if any(not isinstance(c, str) for c in placed):
                unsure.append(op.label)
    people, measure, basis = _carried(combined, [area for _, area in areas]) or (None, None, None)
    return CombinedArea(combined, code, stray, unsure, people, measure, basis)
