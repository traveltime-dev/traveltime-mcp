"""The resources: coverage and taxonomy from the Data API, the methods pages,
the workflow guide, the API reference and the session's results."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml
from fakes import CENTRE

from traveltime_mcp.clients import data_api as data_api_module
from traveltime_mcp.clients import traveltime
from traveltime_mcp.clients.data_api import DataApiError
from traveltime_mcp.results.records import Area
from traveltime_mcp.tools.resources import _METHODS, _SKILL, _TRAVELTIME_ENDPOINTS, BACKEND_ROUTES


def _layers(*available: str, sources: dict[str, list[str]] | None = None) -> dict[str, Any]:
    keys = [
        "places",
        "gov_registers",
        "land_cover",
        "divisions",
        "population",
        "census",
        "transport",
        "environment",
    ]
    return {k: {"available": k in available, "sources": (sources or {}).get(k, [])} for k in keys}


CATALOG = {
    "countries": [
        {
            "code": "AL",
            "name": "Albania",
            "tier": "C",
            "last_refreshed": None,
            "layers": _layers("population", "transport", sources={"population": ["worldpop"]}),
        },
        {
            "code": "GB",
            "name": "United Kingdom",
            "tier": "A",
            "last_refreshed": "2026-09-16T14:24:00+00:00",
            "layers": _layers(
                "places",
                "gov_registers",
                "land_cover",
                "divisions",
                "population",
                "census",
                "transport",
                "environment",
                sources={"environment": ["env_gb_air", "env_gb_gone"]},
            ),
        },
    ],
    "sources": {
        "worldpop": {
            "name": "WorldPop population raster",
            "publisher": "WorldPop",
            "licence": "unverified",
            "vintage": "2020",
            "homepage": "https://www.worldpop.org/",
        },
        "env_gb_air": {
            "name": "Defra PCM air quality",
            "publisher": "Defra",
            "licence": "Open Government Licence v3.0",
            "vintage": "2024",
            "homepage": "https://uk-air.defra.gov.uk/",
        },
    },
}


@pytest.fixture
def read(server, data_api):
    async def catalog() -> dict[str, Any]:
        return CATALOG

    async def catalog_country(country: str) -> dict[str, Any] | None:
        return next((c for c in CATALOG["countries"] if c["code"] == country.upper()), None)

    data_api.catalog, data_api.catalog_country = catalog, catalog_country

    async def read(uri: str) -> str:
        (contents,) = await server.read_resource(uri)
        text: str = contents.content
        return text

    return read


async def test_the_countries_resource_lists_coverage_layers_and_build_date(read):
    text = await read("coverage://countries")
    assert "| AL | Albania | public transport only | population, public transport | unknown |" in text
    assert (
        "| GB | United Kingdom | full data | places, government registers, land cover, admin divisions, "
        "population, census, public transport, environment | 2026-09-16 |"
    ) in text


async def test_a_country_resource_names_each_layers_sources_and_what_it_lacks(read):
    gb = await read("coverage://countries/gb")
    assert gb.startswith("# United Kingdom (GB) — full data")
    assert "Public transport only" not in gb
    assert (
        "## Environment\n- **Defra PCM air quality** — Defra; licence: Open Government Licence v3.0; "
        "edition: 2024; <https://uk-air.defra.gov.uk/>\n- `env_gb_gone`"
    ) in gb
    al = await read("coverage://countries/AL")
    assert (
        "Not carried for Albania: places, government registers, land cover, admin divisions, census, "
        "environment." in al
    )
    assert "Public transport only: the POIs are public-transport stops" in al
    assert "serves no country with code 'IE'" in await read("coverage://countries/IE")


async def test_coverage_says_when_the_catalog_is_down(read, data_api):
    async def down(*args: Any) -> Any:
        raise DataApiError("Data backend unavailable (HTTP 503)")

    data_api.catalog = data_api.catalog_country = down
    for uri in ("coverage://countries", "coverage://countries/GB"):
        assert (await read(uri)).startswith("Could not load the data catalog: ")


async def test_the_taxonomy_lists_ids_with_a_countrys_counts(read):
    text = await read("taxonomy://categories/gb")
    assert "## food_and_drink — Food & Drink (9)" in text
    assert "- **cafe** — Cafe (9): cafe (9)" in text
    assert "The counts below are for GB" in text
    assert "is not a country the Data API serves" in await read("taxonomy://categories/IE")


async def test_the_session_resource_is_exports_list(read, app, tt):
    tt.hits = 5
    rid = app.store.put(Area(cells={CENTRE: 60}), "A catchment")
    assert (await read("results://session")).splitlines() == [
        "# Session results",
        "",
        "Session results: 1, newest first. TravelTime hits this session: 5.",
        f"- `{rid}` (area): A catchment",
    ]


@pytest.mark.parametrize(
    ("page", "terms"),
    [
        # network_adequacy sends the model here for the hand-off to location_allocation.
        ("adequacy", ["`max-coverage`", "`required_ids`", "`facility_count`", "`cutoff_minutes`"]),
        # market_share's `method` sends it here to choose huff or nearest.
        ("huff", ['`method="nearest"`', "pharmacies", "supermarkets", "nearest share"]),
    ],
)
async def test_a_methods_page_gives_what_a_tool_sends_the_model_for(read, page, terms):
    text = await read(f"methods://{page}")
    assert text == _METHODS[page] and all(t in text for t in terms)
    assert "Available: huff, location-allocation, adequacy" in await read("methods://gravity")


async def test_the_guide_is_the_skill_without_its_frontmatter(read):
    text = await read("guide://workflows")
    assert _SKILL.read_text(encoding="utf-8").endswith(text) and not text.startswith("---")
    # Claude Code and Codex read the same file; the format caps the description.
    front = yaml.safe_load(_SKILL.read_text(encoding="utf-8").split("---\n")[1])
    assert front["name"] == _SKILL.parent.name == "location-intelligence"
    assert len(front["description"]) <= 1024


async def test_the_api_reference_links_every_endpoint_and_route_the_clients_call(read):
    text = await read("apis://reference")
    for path, slug, _ in _TRAVELTIME_ENDPOINTS:
        assert f"| `{path}` |" in text and f"<https://docs.traveltime.com/api/reference/{slug}>" in text
    assert "<https://docs.traveltime.com/data/openapi.json>" in text
    source = Path(data_api_module.__file__).read_text(encoding="utf-8")
    renames = {
        "{boundary_id}": "{id}",
        "{sid}": "{id}",
        "{lid}": "{id}",
        "{place_id}": "{id}",
        "{kind}": "stations",
    }
    called = set()
    for path in re.findall(r'"(/v1/[^"]*)"', source):
        for old, new in renames.items():
            path = path.replace(old, new)
        called.add(path)
    listed = "\n".join(routes for _, routes, _ in BACKEND_ROUTES)
    assert called and all(f"`{path}`" in listed for path in called)
    sdk_paths = {
        "h3_fast": "/v4/h3/fast",
        "h3": "/v4/h3",
        "time_filter_fast": "/v4/time-filter/fast",
        "time_filter": "/v4/time-filter",
        "time_map_fast": "/v4/time-map/fast",
        "time_map": "/v4/time-map",
        "distance_map": "/v4/distance-map",
        "routes": "/v4/routes",
        "supported_locations": "/v4/supported-locations",
        "geocoding": "/v4/geocoding/search",
        "reverse_geocoding": "/v4/geocoding/reverse",
        "map_info": "/v4/map-info",
    }
    sdk_calls = set(
        re.findall(
            r"self\._(?:client|geocoder|prober)\.(\w+)", Path(traveltime.__file__).read_text(encoding="utf-8")
        )
    ) - {"close"}
    assert sdk_calls and sdk_calls <= set(sdk_paths)
    assert {sdk_paths[m] for m in sdk_calls} <= {path for path, _, _ in _TRAVELTIME_ENDPOINTS}
