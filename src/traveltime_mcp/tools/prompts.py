"""Guided-workflow prompts: each a short recipe that steers a multi-tool study.
A recipe names only ids the tools return."""

from __future__ import annotations

from typing import Annotated, Literal

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from traveltime_mcp.context import AppContext
from traveltime_mcp.tools.params import TravelMode


def register(mcp: MCPServer, app: AppContext) -> None:
    @mcp.prompt()
    def site_selection_study(
        city: str,
        category: Annotated[str, Field(description="What is opening, e.g. 'coffee shop'.")] = "retail store",
        minutes: int = 20,
        mode: TravelMode = "driving",
    ) -> str:
        """Evaluate candidate sites for a new location in a city."""
        return (
            f"Run a site-selection study for a new {category} in {city}.\n\n"
            "1. `geocode` each candidate site (a file of addresses goes in as `file`).\n"
            "2. One `isochrone` call with every candidate in `origins` (each `{geo_id}`, "
            'or the file\'s `{points_id}`), `combine="each"`, '
            f"bands_minutes=[{minutes}], mode={mode!r} and include_population=true: a "
            f"{minutes}-minute {mode} catchment per candidate, each stored as an area_id.\n"
            "3. One `area_data` call with every catchment in `area_ids`, to compare "
            "them side by side: population, demographics and POI mix, plus a `count` "
            f"of {category} competitors: map {category!r} to its category id from "
            "`taxonomy://categories` (e.g. 'cafe' for a coffee shop), or name a chain "
            "as `brand:Name@kind`.\n"
            "4. For the leading catchments, `pois` to list the named competitors and "
            "nearby complementary businesses.\n"
            "5. `market_share` with the competitors as `stores` and one candidate as "
            "`proposed`, a call per candidate, for the trade each would win and take "
            "from them.\n"
            "6. Optionally `rank_cells` within the best catchment to find the strongest "
            "micro-locations.\n"
            "7. `make_map` the catchments and stores into one map and `export` the "
            "winner's catchment.\n\n"
            "Report the recommended site with its population reach, share and the "
            "trade-offs against the runners-up."
        )

    @mcp.prompt()
    def catchment_report(
        location: str,
        minutes: int = 30,
        mode: TravelMode = "driving",
    ) -> str:
        """Profile who and what is reachable from one location."""
        return (
            f"Produce a catchment report for {location} — a {minutes}-minute {mode} "
            "catchment.\n\n"
            f"1. `geocode` {location}.\n"
            f"2. Run `isochrone` from it (bands_minutes=[{minutes}], mode={mode!r}, "
            "include_population=true).\n"
            "3. `area_data` the catchment: population, households, income, demographics, "
            "POI mix; call out any missing data layers.\n"
            "4. Search the catchment with `pois` for its notable amenities and transport.\n"
            "5. `make_map` the catchment and `export` it as GeoJSON.\n\n"
            "Summarise the reachable population and the area's character in a few lines."
        )

    @mcp.prompt()
    def office_relocation_study(
        analysis: Annotated[
            Literal["compare", "areas"],
            Field(description="'compare' named offices, or 'areas' to find zones."),
        ] = "compare",
        mode: TravelMode = "public_transport",
        max_minutes: Annotated[int, Field(description="Longest commute to count as reachable.")] = 60,
    ) -> str:
        """Compare office candidates, or suggest where to look, from employee homes."""
        return (
            "Run an office-relocation study from the employee home locations "
            "(inline as `people`, or a `{file: path}` item in it for a CSV or Excel "
            "sheet of them). If you "
            "don't know how staff get to work, ask before assuming "
            f"{mode}.\n\n"
            f"Use `best_location` with purpose='commute', modes=[{mode!r}], "
            f"max_minutes={max_minutes}, and take the '{analysis}' path:\n"
            "- To weigh named options: pass the offices as `candidates` — each is ranked "
            "on how many staff reach it and their average, median and worst commute.\n"
            "- To find where to look for space: omit candidates — it overlays each employee's "
            "reachability and ranks neighbourhoods by how many employees reach them.\n\n"
            "`make_map` the stored result, and `export` it for the runners-up or the "
            "ranking as `xlsx`. "
            "Report the recommendation and its commute impact."
        )

    @mcp.prompt()
    def network_review(
        standard_minutes: Annotated[int, Field(description="Access standard every member should meet.")] = 30,
        mode: TravelMode = "driving",
    ) -> str:
        """Check whether a set of facilities meets a travel-time standard for a
        set of people (clinics for patients, depots for customers, …)."""
        return (
            "Review whether a network of facilities meets a "
            f"{standard_minutes}-minute {mode} access standard for the people it "
            "serves.\n\n"
            "1. Assemble the people or demand points (`members`, optionally with a "
            "`county` for a regional breakdown), the active `facilities`, and any "
            "`candidates` that could join the network.\n"
            "2. `network_adequacy` with analysis='all' — it returns headline coverage, "
            "a per-facility drop-out stress test (which sites are critical), and the "
            "add-provider ranking (which candidate lifts coverage most). It stores the "
            "matrix.\n"
            "3. `make_map` the stored matrix to see members, facilities and coverage "
            "links; `export` the matrix as `xlsx`.\n\n"
            "Report the coverage %, the most critical facilities, the worst-served "
            "counties, and the best candidate to add. To pick several candidates "
            "together, run `location_allocation` (`max-coverage`) on the stored matrix; "
            "it keeps the current facilities open, counted in `facility_count`."
        )

    @mcp.prompt()
    def find_areas(
        request: Annotated[str, Field(description="What makes an area good, in plain words.")],
        city: str,
    ) -> str:
        """Find the best areas matching an open-ended 'good place for…' request."""
        return (
            f'Find the best areas in {city} for: "{request}".\n\n'
            "Translate the request into structured inputs.\n\n"
            f"1. `divisions` with division={city!r} and its ISO-2 `country` as the study area; "
            "if the request names an "
            'anchor ("within 20 minutes of work"), `geocode` it and use an `isochrone` '
            "instead. If the area has more cells than `rank_cells` can rank, the reply "
            "says how to narrow it.\n"
            "2. Turn the request's wishes into `weights` (a category/group id → weight "
            "map; negative to avoid) and `rank_cells` inside the area.\n"
            "3. `geocode` the top few places by name (with `country`) and run `pois` there with a "
            "`radius_m` to sanity-check the mix on the ground.\n"
            "4. `make_map` the area together with the ranking's stored `cells_id`, so "
            "the scores draw as their own layer.\n\n"
            "Present the top few areas, why each fits, and any caveats from missing "
            "data layers."
        )
