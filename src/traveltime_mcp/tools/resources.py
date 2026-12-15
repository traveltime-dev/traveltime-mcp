"""Reference resources the model reads to drive the tools.

`taxonomy://categories` (and `/{country}`, with that country's counts) and
`coverage://countries` come live from the Data API, the taxonomy falling back
on a bundled list when it can't be read; `methods://{method}` is the text tool
descriptions point to; `guide://workflows` is the `location-intelligence`
skill; `results://session` lists the result store.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from traveltime_mcp.clients.data_api import DataApiError
from traveltime_mcp.context import AppContext
from traveltime_mcp.core.text import md_cell
from traveltime_mcp.engine.categories import Taxonomy, bundled, categories
from traveltime_mcp.errors import InputError
from traveltime_mcp.tools.export import session_lines
from traveltime_mcp.tools.output import Missing, missing_lines

_SKILL = Path(__file__).parents[1] / "skills" / "location-intelligence" / "SKILL.md"

# The published request surface of the endpoints this server calls, which is
# authoritative over any SDK's models.
_TRAVELTIME_DOCS = "https://docs.traveltime.com/api/reference"
_TRAVELTIME_ENDPOINTS = [
    (
        "/v4/h3/fast",
        "h3-fast",
        "Core catchments — `isochrone`, `best_location`, `market_share`, `coverage_overlap`",
    ),
    ("/v4/h3", "h3", "Custom catchments, taken instead when a clock time is given"),
    (
        "/v4/time-filter/fast",
        "time-filter-fast",
        "Core matrices — `travel_time_matrix`, `best_location` with candidate sites, "
        "and the tools built on them",
    ),
    (
        "/v4/time-filter",
        "travel-time-distance-matrix",
        "Custom matrices, taken instead when a clock time is given",
    ),
    (
        "/v4/time-map/fast",
        "isochrones-fast",
        'Core polygon isochrones — `isochrone` with `output="polygon"`, and its '
        "`union` / `intersection` of origins",
    ),
    ("/v4/time-map", "isochrones", "Custom polygon isochrones, taken instead when a clock time is given"),
    (
        "/v4/distance-map",
        "distance-map",
        "isodistance polygons — `isochrone` with `bands_metres`, always Custom",
    ),
    ("/v4/routes", "routes", "`route`, which is always Custom"),
    (
        "/v4/supported-locations",
        "supported-locations",
        "which TravelTime map an unreached `travel_time_matrix` pair's ends are on, to say "
        "which pairs cross between them",
    ),
    ("/v4/geocoding/search", "geocoding-search", "`geocode`"),
    ("/v4/geocoding/reverse", "geocoding-reverse", "the place names on a stored result"),
    ("/v4/map-info", "map-info", "`about`, to check the keys reach the TravelTime API"),
]

_DATA_DOCS = "https://docs.traveltime.com/data"
DATA_SPEC = f"{_DATA_DOCS}/openapi.json"
# The Data API's routes, each group with the docs family that covers it.
BACKEND_ROUTES = [
    ("Catalogue", "`/v1/catalog`, `/v1/catalog/{country}`, `/v1/categories`", "catalog"),
    ("Population and census", "`/v1/demographics/cells`", "demographics"),
    ("Places (POIs)", "`/v1/places`, `/v1/places/{id}`, `/v1/places/cells`", "places"),
    (
        "Boundaries (admin divisions)",
        "`/v1/boundaries`, `/v1/boundaries/{id}`, `/v1/boundaries/cells`",
        "boundaries",
    ),
    ("Cell ranking", "`/v1/custom-scores/cells`", "custom-scores"),
    (
        "Public transport",
        "`/v1/transport/transit/stations`, "
        "`/v1/transport/transit/stations/{id}`, `/v1/transport/transit/lines`, "
        "`/v1/transport/transit/lines/{id}`, `/v1/transport/transit/stations/cells`, "
        "`/v1/transport/transit/lines/cells`",
        "transport",
    ),
    ("Transit coverage", "`/v1/proximity/cells`", "proximity"),
    ("Motorway junctions", "`/v1/transport/roads/access`", "transport"),
    ("Neighbourhood (environment)", "`/v1/neighbourhood/cells`", "neighbourhood"),
    ("Open spaces (land cover)", "`/v1/open-spaces`, `/v1/open-spaces/cells`", "open-spaces"),
]

# The catalog's layer keys, as a reader would name them.
LAYER_LABELS = {
    "places": "places",
    "gov_registers": "government registers",
    "land_cover": "land cover",
    "divisions": "admin divisions",
    "population": "population",
    "census": "census",
    "transport": "public transport",
    "environment": "environment",
    "proximity": "proximity",
    "roads": "motorway junctions",
}

_COVERAGE = {"A": "full data", "B": "full data", "C": "public transport only"}
_PT_ONLY = "Public transport only: the POIs are public-transport stops and there are no admin divisions."
_LAYERS_NOTE = (
    "Coverage and layers are what the country is registered for; a layer can be "
    "listed before every area of it is loaded, so an empty result inside a "
    "listed layer means unsurveyed, not absent."
)
_TIER_LEGEND = f"{_PT_ONLY} {_LAYERS_NOTE}"

_USAGE = (
    "Ids for `pois` category filters and `{category, area_id}` point references. "
    "A bare id that names two levels "
    "(`cafe`, `restaurant`, `school`) resolves to the broader one "
    "and matches every leaf under it; prefix `detail:` (e.g. "
    "`detail:cafe`) to pin it to the leaf. A filter keeps POIs listing "
    "the id or one under it anywhere."
)


def _counts_note(taxonomy: Taxonomy, *, asked: bool) -> str:
    if not taxonomy.live:
        return (
            "Ids are identical in every country. The Data API could not be read, "
            f"so this is the bundled list of {bundled()['snapshot']}, without counts: "
            "it says nothing about which ids are populated where."
        )
    if not taxonomy.country:
        where = "the Data API's default country"
    else:
        where = taxonomy.country + ("" if asked else ", the Data API's default country")
    return (
        f"Ids are identical in every country. The counts below are for {where}: an id at 0 has no POIs there."
    )


def _count(node: dict[str, Any]) -> str:
    return f" ({node['count']:,})" if node.get("count") is not None else ""


def _category_line(cat: dict[str, Any], leaves: list[dict[str, Any]]) -> str:
    listed = ", ".join(f"{d['id']}{_count(d)}" for d in leaves)
    label = cat.get("display_name") or cat["id"]
    return f"- **{cat['id']}** — {label}{_count(cat)}" + (f": {listed}" if listed else "")


def _group_line(group: dict[str, Any]) -> str:
    name = group.get("display_name") or group["id"]
    return f"## {group['id']} — {name}{_count(group)}"


def _bundled_missing(taxonomy: Taxonomy) -> list[Missing]:
    if taxonomy.live:
        return []
    return [
        Missing(
            what="live category ids and counts",
            why=f"{(taxonomy.why or '').rstrip('.')}; these are the bundled ids of "
            f"{bundled()['snapshot']}, which may lag the Data API's",
            how_to_get_it="retry once the Data API is reachable",
        )
    ]


def _render_taxonomy(taxonomy: Taxonomy, *, asked: bool = False) -> str:
    """The whole taxonomy with its detail leaves and counts, and what is
    missing from it; `asked` when the caller named the country."""
    body: list[str] = []
    for group in taxonomy.groups:
        cats = group.get("categories", [])
        body += ["", _group_line(group), *(_category_line(c, c.get("detail", [])) for c in cats)]
    lines = ["# POI taxonomy", "", _USAGE, "", _counts_note(taxonomy, asked=asked), *body]
    return "\n\n".join(["\n".join(lines), *missing_lines(_bundled_missing(taxonomy))])


_METHODS = {
    "huff": (
        "# Huff gravity model\n\n"
        '`market_share` with `method="huff"` (its default). Estimates each store\'s '
        "expected market share. For every populated cell a "
        "store reaches, capture probability is `attractiveness**alpha / "
        "travel_time**beta` (a journey under a minute counts as one), normalised across "
        "the stores that reach the cell, then "
        "weighted by the cell's population. Summing over cells gives each store's "
        "expected customers and share.\n\n"
        "- `alpha` (default 1) weights attractiveness; `beta` (default 2) is the "
        "travel-time decay — higher beta = more local.\n"
        "- Attractiveness defaults to nearby POI density (a proxy for pull), floored "
        "by a store's `size`; supply `attractiveness` per store to override.\n"
        '- `method="nearest"` is the steep-decay limit: each cell goes wholly to the '
        "fastest store (a travel-time Voronoi). Use it where people go to the "
        "closest store whatever it is (pharmacies, convenience stores, bank branches, "
        "depots, clinics), for sales territories, or with no sound attractiveness "
        "figure; use Huff where stores differ in pull and customers trade distance "
        "against it (supermarkets, malls, gyms, restaurants). A store whose Huff "
        "share is far above its nearest share wins on pull rather than on location.\n"
        "- Pass `proposed` stores to run the model before and after adding them: "
        "what each existing store loses is the cannibalisation.\n"
        "- Reuse a single-origin, single-band `isochrone` (`area_id`) as a store, "
        "with that band's mode and minutes, so the same search is not repeated."
    ),
    "location-allocation": (
        "# Location–allocation\n\n"
        "Chooses which facilities to open (and which demand each serves) from a "
        "travel-time `matrix_id`. Seven problem types:\n\n"
        "- **p-median** — minimise total demand-weighted travel time for p facilities.\n"
        "- **max-coverage** — cover the most demand within a time cutoff for p facilities.\n"
        "- **min-facilities** — fewest facilities to cover all reachable demand within the cutoff.\n"
        "- **capacitated** — p-median with per-facility capacity limits.\n"
        "- **attendance** — gravity-shared demand (the gravity of `methods://huff`), "
        "maximise attendance.\n"
        "- **market-share** / **target-share** — win share against competitors, or hit "
        "a target share with the fewest sites.\n\n"
        "Build the matrix with `travel_time_matrix` (origins = demand with population "
        "weights, destinations = candidate facilities), then solve."
    ),
    "adequacy": (
        "# Network adequacy\n\n"
        "Scores a set of facilities against a max-travel-time *standard* for a set of "
        "people — patients and GPs, homes and fire stations, customers and depots. "
        "A member is **covered** when its nearest active facility is within "
        "`standard_minutes`. One matrix (members → facilities and candidates) is "
        "fetched and reused across three "
        "analyses, selected by `analysis`:\n\n"
        "- **coverage** — headline % covered, per-facility load, per-county breakdown.\n"
        "- **dropout** — per-facility criticality: members lost if that facility drops "
        "out (i.e. members whose only within-standard provider is it).\n"
        "- **add-provider** (`optimize`) — ranks off-network `candidates` by coverage "
        "lift (newly covered members / headline gain).\n"
        "- **all** — runs the three together.\n\n"
        "Each candidate's lift is measured on its own. To choose several sites "
        "together, run `location_allocation` (`max-coverage` for the best k to add, "
        "`min-facilities` for the fewest that cover all reachable demand) on the stored matrix, "
        "with the standard as `cutoff_minutes`. It keeps the current facilities open "
        "as `required_ids` (`facility_count` counts them; `[]` lets them close). Build "
        "the matrix with `travel_time_matrix` instead when demand should be weighted "
        "(by population, say)."
    ),
}


def register(mcp: MCPServer, app: AppContext) -> None:
    @mcp.resource("taxonomy://categories", mime_type="text/markdown")
    async def taxonomy_categories() -> str:
        """The POI taxonomy (group → category → detail ids) for filtering and
        weighting; prefix an ambiguous id with `detail:` to pin it to the leaf.
        `taxonomy://categories/{country}` gives one country's counts."""
        return _render_taxonomy(await categories(app.data_api()))

    @mcp.resource("taxonomy://categories/{country}", mime_type="text/markdown")
    async def taxonomy_country(country: str) -> str:
        """The POI taxonomy with one country's count per id: an id at 0 has
        no POIs there."""
        try:
            taxonomy = await categories(app.data_api(), country=country)
        except InputError as exc:
            # A resource's error reaches the client without its words.
            return str(exc)
        return _render_taxonomy(taxonomy, asked=True)

    @mcp.resource("coverage://countries", mime_type="text/markdown")
    async def coverage_countries() -> str:
        """Every country the Data API serves: its coverage, which data
        layers it carries, and when its POI data was built."""
        try:
            data = await app.data_api().catalog()
        except DataApiError as exc:
            return f"Could not load the data catalog: {exc}"
        lines = [
            "# Data coverage by country",
            "",
            _TIER_LEGEND,
            "",
            "| code | name | coverage | layers | data built |",
            "|---|---|---|---|---|",
        ]
        for c in data.get("countries", []):
            layers = ", ".join(
                LAYER_LABELS.get(k, k) for k, v in (c.get("layers") or {}).items() if v["available"]
            )
            built = (c.get("last_refreshed") or "unknown")[:10]
            coverage = _COVERAGE.get(c["tier"], c["tier"])
            lines.append(f"| {c['code']} | {md_cell(c['name'])} | {coverage} | {layers or '—'} | {built} |")
        lines += ["", "Read `coverage://countries/{code}` for the sources behind each layer."]
        return "\n".join(lines)

    @mcp.resource("coverage://countries/{code}", mime_type="text/markdown")
    async def coverage_country(code: str) -> str:
        """One country's data layers and the published sources behind each —
        publisher, licence, edition and homepage."""
        data_api = app.data_api()
        try:
            country = await data_api.catalog_country(code)
            sources = (await data_api.catalog()).get("sources", {})
        except DataApiError as exc:
            return f"Could not load the data catalog: {exc}"
        if country is None:
            return (
                f"The Data API serves no country with code {code.upper()!r}; "
                "`coverage://countries` lists the ones it does."
            )
        built = (country.get("last_refreshed") or "unknown")[:10]
        coverage = _COVERAGE.get(country["tier"], country["tier"])
        legend = _TIER_LEGEND if country["tier"] == "C" else _LAYERS_NOTE
        lines = [
            f"# {country['name']} ({country['code']}) — {coverage}",
            "",
            f"POI data built {built}. {legend}",
            "",
            'A licence of "unverified" means the Data API has not confirmed one yet, '
            "not that the data is unlicensed.",
        ]
        missing = []
        for key, layer in (country.get("layers") or {}).items():
            label = LAYER_LABELS.get(key, key)
            if not layer["available"]:
                missing.append(label)
                continue
            lines += ["", f"## {label[:1].upper()}{label[1:]}"]
            for sid in layer["sources"]:
                src = sources.get(sid)
                if src is None:
                    lines.append(f"- `{sid}`")
                    continue
                lines.append(
                    f"- **{md_cell(src['name'])}** — {src['publisher']}; licence: "
                    f"{src['licence']}; edition: {src['vintage']}; <{src['homepage']}>"
                )
        if missing:
            lines += ["", f"Not carried for {country['name']}: {', '.join(missing)}."]
        return "\n".join(lines)

    @mcp.resource("methods://{method}", mime_type="text/markdown")
    def methods(method: str) -> str:
        """A concise explainer for a method: huff, location-allocation or adequacy."""
        text = _METHODS.get(method)
        if text is None:
            return f"Unknown method {method!r}. Available: {', '.join(_METHODS)}."
        return text

    @mcp.resource("guide://workflows", mime_type="text/markdown")
    def guide_workflows() -> str:
        """Read before the first tool call: which tool answers which question,
        chaining stored ids, Core or Custom, limits, files and maps."""
        return _SKILL.read_text(encoding="utf-8").split("---\n", 2)[2].lstrip()

    @mcp.resource("apis://reference", mime_type="text/markdown")
    def apis_reference() -> str:
        """Where the two upstream APIs document the requests this server
        sends — read these before concluding from the
        bundled SDK's models that a parameter does not exist."""
        lines = [
            "# Upstream API references",
            "",
            "The API reference is authoritative for request parameters: the TravelTime "
            "pages and the Data API spec below say what a request may carry.",
            "",
            "## TravelTime API",
            "",
            "| endpoint | used by | reference |",
            "|---|---|---|",
        ]
        for path, slug, used_by in _TRAVELTIME_ENDPOINTS:
            lines.append(f"| `{path}` | {used_by} | <{_TRAVELTIME_DOCS}/{slug}> |")
        lines += [
            "",
            f"Error codes: <{_TRAVELTIME_DOCS}/error-codes>.",
            "",
            "## Data API",
            "",
            f"Docs: <{_DATA_DOCS}>; errors and the rate limit: <{_DATA_DOCS}/errors>. "
            f"A listed route's parameters are in the spec: <{DATA_SPEC}>; "
            "for agents: <https://docs.traveltime.com/llms.txt>. "
            "The routes this server calls, each with its docs family:",
            "",
        ]
        lines += [
            f"- **{group}** — {routes} — <{_DATA_DOCS}/{family}>" for group, routes, family in BACKEND_ROUTES
        ]
        return "\n".join(lines)

    @mcp.resource("results://session", mime_type="text/markdown")
    def results_session() -> str:
        """This run's stored results (id, kind, summary), and the TravelTime
        hits used."""
        return "\n".join(["# Session results", "", *session_lines(app)])
