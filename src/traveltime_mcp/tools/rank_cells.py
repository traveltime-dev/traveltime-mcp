"""`rank_cells`: ranking an area's cells by weighted walks."""

from __future__ import annotations

from typing import Annotated

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from traveltime_mcp.context import AppContext
from traveltime_mcp.core.text import md_cell
from traveltime_mcp.engine.countries import area_country
from traveltime_mcp.engine.place_names import UNNAMED, busiest_places
from traveltime_mcp.engine.rank_cells import FAR_S, RankedCell, rank, rank_weights
from traveltime_mcp.results.records import Cells, Group
from traveltime_mcp.tools.output import (
    PLACES_INLINE,
    PLACES_TEXT,
    QUERY,
    Reply,
    StrictModel,
    ToolOutput,
    fits_inline,
    structured,
)


class RankSummary(StrictModel):
    area_id: str
    country: str
    weights: dict[str, float]
    shown: int = Field(description="the top `limit` cells")
    scored_cells: int = Field(description="cells scoring above 0")
    total_cells: int = Field(description="cells in the area, at resolution 9")
    stored_cells: int = Field(description="scored cells kept on the stored result")
    cells_inline: bool = Field(description="false when the ranked cells are only stored")
    tied_cells: int | None = Field(
        default=None, description="how many cells share the top score; absent when none do"
    )


class RankedCellRow(StrictModel):
    rank: int
    h3: str
    place: str
    score: float
    minutes: int | None = Field(default=None, description="null for a cell with no travel time")
    walk_minutes: dict[str, float | None] = Field(
        description="its walk to the nearest of each weight's category, the walks the score is "
        "made of; measured cell to cell, so categories in the same nearest cell share a time; null "
        f"past {FAR_S // 60} minutes or where no one lives",
    )


class RankedPlace(StrictModel):
    place: str
    h3: str = Field(description="its best cell")
    score: float = Field(description="its best cell's score")
    cells: int = Field(description="how many of the stored top cells fall in this place")
    walk_minutes: dict[str, float | None] = Field(
        description="its best cell's walk to each weight's category"
    )


class RankData(StrictModel):
    cells: list[RankedCellRow] | None = Field(default=None, description="the top `limit`, best first")
    places: list[RankedPlace] | None = Field(
        default=None,
        description="the ranked cells grouped into named places (neighbourhood-sized), ranked by each "
        f"place's best cell; the top {PLACES_INLINE}",
    )


class RankIds(StrictModel):
    cells_id: str


class RankOutput(ToolOutput):
    summary: RankSummary | None = None
    data: RankData | None = None
    ids: RankIds | None = None


def _walks(cell: RankedCell) -> dict[str, float | None]:
    return {k: None if s is None else round(s / 60, 1) for k, s in cell.walk_s.items()}


def register(mcp: MCPServer, app: AppContext) -> None:
    @mcp.tool(annotations=QUERY)
    @structured(RankOutput)
    async def rank_cells(
        area_id: str,
        weights: Annotated[
            dict[str, float],
            Field(
                description="Category or group id → weight; negative to avoid it. An id it can't rank "
                "lists those it can."
            ),
        ],
        limit: int = 20,
        country: Annotated[
            str | None, Field(description="ISO-2 code; only for an area stored without one.")
        ] = None,
    ) -> Reply:
        """Rank the cells of a stored `area_id` by weighted walks: where in a
        catchment or district is near what someone wants, and far from what
        they don't. Each weight counts the walk from a cell to the nearest
        place of its category: all of the weight on the doorstep, none at 15
        minutes or more, in proportion between (a 5-minute walk earns two
        thirds), and taken away when negative. A cell scores its points over
        the most the positive weights can give, so 1 is every wish on the
        doorstep; equal scores go to the shorter travel time. Cells are ranked
        at resolution 9. Returns the top `limit` cells and, best
        first, the named places of the cells it stores as a `cells_…` result.
        One ranking scores a limited number of cells; past that, rank a smaller
        `divisions` part or cut the area with `combine`.
        """
        weights = rank_weights(weights)
        area = app.store.require_area(area_id)
        code = await area_country(app.data_api(), app.countries, area, ref=area_id, given=country)
        ranking = await rank(app.data_api(), area, country=code, weights=weights)
        ranked = ranking.cells
        # A bad `limit` must not slice from the end.
        shown = ranked[: max(1, limit)]
        names = await app.cell_names([c.h3 for c in shown])
        scores = {c.h3: c.score for c in ranked}
        cells_id = app.store.put(
            Cells(
                value_label="score",
                ranked=True,
                country=code,
                groups=(
                    Group(
                        id="ranked",
                        name=f"Ranked cells — {area_id}",
                        cells=dict(scores),
                        metrics={"scored_cells": ranking.scored, "total_cells": ranking.total},
                    ),
                ),
            ),
            f"Ranked cells — {len(ranked):,} scored in `{area_id}` ({code})",
        )
        rows = [
            RankedCellRow(
                rank=i,
                h3=c.h3,
                place=names.get(c.h3, UNNAMED),
                score=round(c.score, 4),
                minutes=None if c.travel_time_s is None else round(c.travel_time_s / 60),
                walk_minutes=_walks(c),
            )
            for i, c in enumerate(shown, start=1)
        ]
        places = await busiest_places(app.cell_names, scores, by="best")
        by_cell = {c.h3: c for c in ranked}
        top_places = [
            RankedPlace(
                place=p.name,
                h3=p.best,
                score=round(scores[p.best], 4),
                cells=p.cells,
                walk_minutes=_walks(by_cell[p.best]),
            )
            for p in places.places[:PLACES_INLINE]
        ]
        inline = fits_inline(rows)
        scored, total, tied = ranking.scored, ranking.total, ranking.tied
        reply = Reply(
            RankOutput(
                summary=RankSummary(
                    area_id=area_id,
                    country=code,
                    weights=weights,
                    shown=len(shown),
                    scored_cells=scored,
                    total_cells=total,
                    stored_cells=len(ranked),
                    cells_inline=inline,
                    tied_cells=tied if tied > 1 else None,
                ),
                data=RankData(cells=rows if inline else None, places=top_places or None),
                ids=RankIds(cells_id=cells_id),
            ),
            head=[
                f"Ranked cells — `{area_id}` ({code}): all {total:,} cells in the area ranked, the best "
                f"{len(shown):,} shown"
                + (f"; {total - scored:,} score 0 or less" if total > scored else "")
                + "; weights "
                + ", ".join(f"{k}={v:g}" for k, v in weights.items())
                + f". Top {len(ranked):,} scored cells stored.",
                *(
                    [
                        f"Best places by best-cell score{places.scope()}: "
                        + " · ".join(f"{md_cell(p.place)} {p.score:.4f}" for p in top_places[:PLACES_TEXT])
                        + "."
                    ]
                    if top_places
                    else []
                ),
                *(
                    [
                        f"The top {tied:,} cells share a score of {ranked[0].score:.4f} and are listed "
                        "by travel time"
                        + (
                            ", in no particular order where that is equal or missing"
                            if ranking.tie_unbroken
                            else ""
                        )
                        + (f"; {tied - len(shown):,} of them aren't shown" if tied > len(shown) else "")
                        + " (walks are timed cell to cell, so neighbouring cells share them)."
                    ]
                    if tied > 1
                    else []
                ),
            ],
            rows=[
                f"{r.rank}. `{r.h3}` {r.place} — score {r.score:.4f}, "
                + ("—" if r.minutes is None else f"{r.minutes} min")
                + "; walks: "
                + ", ".join(f"{k} {'—' if m is None else f'{m:g} min'}" for k, m in r.walk_minutes.items())
                for r in rows
            ],
            more=lambda n: f"… {n} more; `export` writes their scores",
        )
        if not scored:
            reply.basis.notes.append(
                f"No cell scores above 0: no wanted category is within a {FAR_S // 60}-minute "
                "walk (or avoided ones cancel it), or there are no walk times for these cells."
            )
        return reply
