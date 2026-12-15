"""The live category catalogue: its cache, its bundled fallback, and the
category check the POI tools make with it."""

from __future__ import annotations

from typing import Any

import pytest
from fakes import FakeDataApi

from traveltime_mcp.clients.data_api import DataApiError
from traveltime_mcp.engine import categories
from traveltime_mcp.engine.categories import (
    FAILED_RETRY_S,
    RECHECK_AFTER_S,
    TAXONOMY_TTL_S,
    bundled,
    catalogue,
)
from traveltime_mcp.errors import InputError


def counted(supermarket: int = 40, market: int = 5) -> dict[str, Any]:
    return {
        "groups": [
            {
                "id": "shopping",
                "display_name": "Shopping",
                "count": supermarket + market,
                "categories": [
                    {
                        "id": "grocery",
                        "display_name": "Grocery",
                        "count": supermarket + market,
                        "detail": [
                            {"id": "supermarket", "count": supermarket},
                            {"id": "market", "count": market},
                        ],
                    },
                ],
            },
            {
                "id": "food_and_drink",
                "display_name": "Food & Drink",
                "count": 9,
                "categories": [
                    {
                        "id": "cafe",
                        "display_name": "Cafe",
                        "count": 9,
                        "detail": [{"id": "cafe", "count": 9}],
                    },
                ],
            },
        ]
    }


FULL = {"groups": bundled()["groups"]}


class Taxonomies(FakeDataApi):
    """The taxonomy route answered from `answers` by country, else as the
    shared fake answers it; `down` makes it fail."""

    def __init__(self, answers: dict[str, dict[str, Any]] | None = None, down: bool = False) -> None:
        super().__init__()
        self.answers = answers or {}
        self.down = down
        self.reads: list[str | None] = []

    async def categories(self, *, country: str | None) -> dict[str, Any]:
        self.reads.append(country)
        if self.down:
            raise DataApiError("The Data API isn't available just now; try again shortly.")
        if country in self.answers:
            return self.answers[country]
        return await super().categories(country=country)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    now = [1000.0]
    monkeypatch.setattr(categories, "_clock", lambda: now[0])
    return now


async def unknown(api: FakeDataApi, category: str) -> str:
    text = (await catalogue(api).check(category, "GB")).unknown
    assert text is not None
    return text


async def test_a_countrys_taxonomy_is_read_again_after_the_ttl(clock: list[float]) -> None:
    api = Taxonomies()
    cat = catalogue(api)
    first = await cat.taxonomy("gb")
    assert first.live and first.country == "GB"
    assert await cat.taxonomy("GB") is first
    clock[0] += TAXONOMY_TTL_S + 1
    assert await cat.taxonomy("GB") is not first
    assert api.reads == ["GB", "GB"]
    assert catalogue(api) is cat


async def test_without_a_country_the_counts_come_from_one_carrying_places() -> None:
    api = Taxonomies()
    assert (await catalogue(api).taxonomy()).country == "GB"
    assert api.reads == ["GB"]


async def test_an_unreachable_backend_gets_the_bundled_list_and_is_retried_later(
    clock: list[float],
) -> None:
    api = Taxonomies(down=True)
    cat = catalogue(api)
    taxonomy = await cat.taxonomy("GB")
    assert (taxonomy.live, taxonomy.country) == (False, None)
    assert taxonomy.why == "The Data API isn't available just now; try again shortly."
    assert taxonomy.groups == bundled()["groups"]
    await cat.taxonomy("GB")
    assert len(api.reads) == 1
    clock[0] += FAILED_RETRY_S + 1
    api.down = False
    assert (await cat.taxonomy("GB")).live


async def test_a_stale_taxonomy_beats_the_bundled_list(clock: list[float]) -> None:
    api = Taxonomies()
    cat = catalogue(api)
    held = await cat.taxonomy("GB")
    clock[0] += TAXONOMY_TTL_S + 1
    api.down = True
    assert await cat.taxonomy("GB") is held


def test_the_bundled_list_has_the_shape_the_backend_answers_in() -> None:
    data = bundled()
    assert data["snapshot"] and data["groups"]
    for group in data["groups"]:
        assert group["id"] and group["categories"]
        for cat in group["categories"]:
            assert cat["id"] and all(leaf["id"] for leaf in cat["detail"])
            assert "count" not in cat


async def test_a_check_reads_ids_as_the_backend_does() -> None:
    cat = catalogue(Taxonomies())
    assert await cat.check(" Supermarket , CAFE", "gb") == categories.CategoryCheck()
    assert (await cat.check("detail:supermarket", "GB")).unknown is None
    assert "`zzz`" in await unknown(Taxonomies(), "cafe,zzz")
    # `detail:` pins to the leaves, so a group behind it is unknown.
    assert "`detail:shopping`: `shopping` is not a detail leaf; drop the prefix." in await unknown(
        Taxonomies(), "detail:shopping"
    )


async def test_an_unknown_category_gets_the_ids_whose_id_or_name_holds_it() -> None:
    api = Taxonomies({"GB": FULL})
    assert (await unknown(api, "practice")).startswith(
        "Unknown POI category `practice`: ids containing it: `gp_practice` (in `doctor`). "
        "Retry with an id.\nCategory ids by group"
    )
    for slip in ("supermaket", "supermarkett"):
        assert f"`{slip}`: spelled like it: `supermarket`" in await unknown(api, slip)
    assert "`gyms`: spelled like it: `gym`" in await unknown(api, "gyms")
    assert (await catalogue(api).check("gym", "GB")).unknown is None
    # Ids at every level come group first.
    assert "ids containing it: `food_and_drink`, `fast_food`" in await unknown(api, "food")
    # A loose lookalike is no answer ("cafe_bar" is not `cafe`): the id list is.
    loose = await unknown(api, "cafe_bar")
    assert "spelled like it" not in loose and "- food_and_drink:" in loose
    # One unanswered id in a list is enough for the id list, given once.
    mixed = await unknown(api, "quango,supermaket")
    assert "`supermaket`: spelled like it: `supermarket`." in mixed
    assert mixed.count("\n- ") == len(FULL["groups"])


async def test_an_unknown_category_said_in_other_words_gets_the_id_it_means() -> None:
    api = Taxonomies({"GB": FULL})
    assert await unknown(api, "general_practitioner") == (
        "Unknown POI category `general_practitioner`: try `gp_practice` (in `doctor`). Retry with an id."
    )
    for said, meant in [
        ("fitness_centre", "`fitness_center` (in `gym`)"),
        ("rail station", "`train_station`"),
        ("emergency_room", "`hospital`"),
        ("detail:general_practitioner", "`gp_practice` (in `doctor`)"),
        ("A&E", "`hospital`"),
        ("doctor's surgery", "`gp_practice` (in `doctor`)"),
        ("petrol-station", "`gas_station`"),
        ("GP", "`gp_practice` (in `doctor`)"),
    ]:
        assert f"`{said.lower()}`: try {meant}." in await unknown(api, said)
    assert await unknown(api, "Neighbourhoods") == (
        "Unknown POI category `neighbourhoods`: an area, not a POI category; "
        "`divisions` lists a place's areas."
    )


async def test_ids_containing_a_word_come_by_tier_and_stop_at_eight() -> None:
    api = Taxonomies(
        {
            "GB": {
                "groups": [
                    {
                        "id": "shopping",
                        "categories": [
                            {"id": "corner_shop", "detail": [{"id": f"shop_{i}"} for i in range(9)]},
                            {"id": "bakery", "detail": [{"id": "pie_shop"}]},
                        ],
                    }
                ]
            }
        }
    )
    assert (await unknown(api, "shop")).startswith(
        "Unknown POI category `shop`: ids containing it: `shopping`, `corner_shop`, "
        + ", ".join(f"`shop_{i}` (in `corner_shop`)" for i in range(6))
        + " and 4 more."
    )
    assert "spelled like it: `shop_8` (in `corner_shop`)" in await unknown(api, "shop_88")


async def test_a_category_nothing_matches_gets_every_category_id_by_group() -> None:
    api = Taxonomies({"GB": FULL})
    text = await unknown(api, "quango")
    assert "`quango`: no id or name contains it." in text
    health = next(line for line in text.splitlines() if line.startswith("- health_and_wellness:"))
    assert "pharmacy" in health
    assert "gp_practice" not in text  # categories only; the resource has the leaves
    assert text.count("\n- ") == len(FULL["groups"])
    # A bare `detail:` names nothing, so it gets the list too.
    bare = await unknown(api, "detail:")
    assert "`detail:`: no id or name contains it." in bare and "- health_and_wellness:" in bare


async def test_a_check_names_a_category_the_country_has_none_of() -> None:
    cat = catalogue(Taxonomies({"GB": counted(), "NG": counted(supermarket=0, market=0)}))
    assert (await cat.check("supermarket", "GB")).absent == ()
    assert (await cat.check("supermarket,market", "NG")).absent == ("supermarket", "market")
    # A POI matches a list on any id: one populated id keeps the list off it.
    assert (await cat.check("supermarket,cafe", "NG")).absent == ()


async def test_the_bundled_list_neither_refuses_nor_claims_absence() -> None:
    checked = await catalogue(Taxonomies(down=True)).check("brand_new_id", "GB")
    assert checked == categories.CategoryCheck()


async def test_an_id_missing_from_an_older_copy_is_looked_for_again(clock: list[float]) -> None:
    api = Taxonomies({"GB": counted()})
    cat = catalogue(api)
    await cat.taxonomy("GB")
    clock[0] += RECHECK_AFTER_S + 1
    grown = counted()
    grown["groups"][1]["categories"][0]["detail"].append({"id": "brand_new_id", "count": 2})
    api.answers["GB"] = grown
    assert (await cat.check("brand_new_id", "GB")).unknown is None
    assert len(api.reads) == 2
    # Still unknown in the fresh read: refused, without a third read.
    assert (await cat.check("zzz", "GB")).unknown
    assert len(api.reads) == 2
    # A fresh read that fails leaves the id to the backend.
    clock[0] += RECHECK_AFTER_S + 1
    api.down = True
    assert (await cat.check("zzz", "GB")).unknown is None


async def test_the_recheck_read_backs_off_like_the_taxonomy_read(clock: list[float]) -> None:
    api = Taxonomies()
    cat = catalogue(api)
    await cat.taxonomy("GB")
    clock[0] += TAXONOMY_TTL_S + 1
    api.down = True
    await cat.taxonomy("GB")  # fails, and serves the held copy
    for _ in range(3):
        assert (await cat.check("zzz", "GB")).unknown is None
    assert len(api.reads) == 2


async def test_absence_is_only_claimed_from_counts_inside_the_ttl(clock: list[float]) -> None:
    api = Taxonomies({"GB": counted(supermarket=0)})
    cat = catalogue(api)
    assert (await cat.check("supermarket", "GB")).absent == ("supermarket",)
    clock[0] += TAXONOMY_TTL_S + 1
    api.down = True
    # The held copy still lists ids, but its counts may predate a rebuild.
    assert (await cat.check("supermarket", "GB")).absent == ()


async def test_categories_refuses_a_country_the_catalog_does_not_list() -> None:
    api = Taxonomies()
    taxonomy = await categories.categories(api, country="gb")
    assert (taxonomy.live, taxonomy.country) == (True, "GB")
    with pytest.raises(InputError) as refused:
        await categories.categories(api, country="zz")
    assert str(refused.value).startswith("ZZ is not a country the Data API serves")
    assert "`coverage://countries`" in str(refused.value)


async def test_categories_refuses_nothing_while_the_catalog_is_down() -> None:
    api = Taxonomies()

    async def down() -> dict[str, Any]:
        raise DataApiError("down")

    api.catalog = down
    assert (await categories.categories(api, country="ZZ")).country == "ZZ"
