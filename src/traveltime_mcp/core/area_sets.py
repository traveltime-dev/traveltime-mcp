"""Set algebra over areas' cells. No I/O.

An area maps H3 cells to seconds, or None where a cell has no travel time.
Areas built at different resolutions never share a cell id, so operands are
first brought to the finest resolution among them. Refining is safe where
coarsening is not: a coarse cell's children claim no more than the coarse cell
already did, whereas rolling fine cells up would claim reach for ground the
original search never touched.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal

import h3

from traveltime_mcp.errors import InputError

Operation = Literal["union", "intersection", "difference"]

# Refining multiplies cells by 7 per step, so a res-7 catchment of 10k cells is
# ~490k at res 9. Past this every downstream call the result feeds gets
# unwieldy, and the caller is better served by a coarser question.
MAX_CELLS = 250_000


@dataclass(frozen=True)
class Operand:
    label: str
    cells: Mapping[str, int | None]


@dataclass(frozen=True)
class Combined:
    cells: dict[str, int | None]
    resolution: int
    refined: list[str]  # labels of operands brought down to `resolution`
    empty: list[str]  # labels of operands that held no cells

    @property
    def timed(self) -> bool:
        return any(s is not None for s in self.cells.values())

    @property
    def untimed_cells(self) -> int:
        return sum(s is None for s in self.cells.values())


def resolution_of(cells: Iterable[str]) -> int | None:
    first = next(iter(cells), None)
    return h3.get_resolution(first) if first else None


def _refine(cells: Mapping[str, int | None], resolution: int) -> dict[str, int | None]:
    return {
        child: seconds for cell, seconds in cells.items() for child in h3.cell_to_children(cell, resolution)
    }


def combine(operation: Operation, operands: list[Operand]) -> Combined:
    """`union` and `intersection` over all operands; `difference` is the first
    minus every other; one operand comes back as-is. Each result cell takes its
    fastest time among the operands timing it (for `difference`, only the first
    can), preferring operands measured at the finest resolution over refined
    ones; None where none times it.

    An operand with no cells is an empty set, not an error: it adds nothing to
    a union, empties an intersection, and subtracts nothing.
    """
    resolutions = [resolution_of(op.cells) for op in operands]
    empty = [op.label for op, res in zip(operands, resolutions, strict=True) if res is None]
    if len(empty) == len(operands):
        raise InputError(f"{', '.join(empty)} hold(s) no cells, so there is nothing to combine.")
    finest = max(r for r in resolutions if r is not None)
    size = sum(
        len(op.cells) * 7 ** (finest - res)
        for op, res in zip(operands, resolutions, strict=True)
        if res is not None
    )
    if size > MAX_CELLS:
        raise InputError(
            f"Bringing every operand to resolution {finest} makes {size:,} cells, over "
            f"the {MAX_CELLS:,} limit. Rebuild the finer operand at a coarser resolution, "
            "or split the question into smaller areas."
        )
    refined = [
        op.label for op, res in zip(operands, resolutions, strict=True) if res is not None and res != finest
    ]
    sets = [
        dict(op.cells) if res in (None, finest) else _refine(op.cells, finest)
        for op, res in zip(operands, resolutions, strict=True)
    ]
    keys = set(sets[0])
    for cells in sets[1:]:
        if operation == "union":
            keys |= cells.keys()
        elif operation == "intersection":
            keys &= cells.keys()
        else:
            keys -= cells.keys()

    valuers = list(zip(sets, (r == finest for r in resolutions), strict=True))
    if operation == "difference":
        valuers = valuers[:1]
    out: dict[str, int | None] = {}
    # Sorted so the stored order, and the cell a country is probed at, don't
    # vary with the process's set ordering.
    for key in sorted(keys):
        # A refined cell only inherits its parent's centroid time, so a value
        # measured at the finest resolution wins where one exists.
        held = [(s, native) for cells, native in valuers if (s := cells.get(key)) is not None]
        best = [s for s, native in held if native] or [s for s, _ in held]
        out[key] = min(best) if best else None
    return Combined(cells=out, resolution=finest, refined=refined, empty=empty)
