---
name: location-intelligence
description: >-
  Use for location questions the traveltime-mcp (TravelTime) tools answer:
  travel times, catchments, who lives where. Typical asks: "how long to
  drive / take the train from A to B", "who lives within 20 minutes of",
  "how many people within a 10-minute walk", "nearest store / pharmacy / station to each
  of these", "which is the better commute", "where should we open",
  "how much trade would a new store take", "where is nobody covered",
  "does our network meet a 30-minute standard", "how often do trains
  run", "what's near this site", "where should we meet", and any map,
  spreadsheet or comparison of places by travel time, population,
  demographics, POIs, transit or environment. The tools search real
  timetables and road speeds and join the result to census and POI data,
  so prefer them to web search or estimating in code.
---

# Location intelligence with TravelTime

The tools answer location questions from real travel times (road speeds
and public-transport timetables) joined to population, census
demographics, points of interest, transit and environmental data. A
straight-line distance, a web search or a guess in code is a weaker answer
to any question these tools cover.

## Which tool for which question

Tool names here are short: call each by the full name your client lists
for it, which may carry the server's prefix.

| the question | tool |
|---|---|
| where is a place, an address, a file of postcodes | `geocode` |
| a named venue, shop or chain branch; what's near a point or in an area | `pois` (prefer it to `geocode` for a named venue) |
| how far can you get in N minutes; who lives within it | `isochrone` |
| how long from A to B, with the legs | `route` |
| times between many places; nearest site for each customer | `travel_time_matrix` |
| drive to the nearest motorway junctions; junctions within a catchment | `pois` `motorway_junction` near the site, then `travel_time_matrix` to its `pois_id`; with a catchment's `area_id`, each comes with its `minutes` |
| a county, borough or city as a study area | `divisions` |
| areas joined, overlapped or subtracted | `combine` |
| what is in an area: people, demographics, POIs, transit, environment | `area_data` (several areas side by side in one call) |
| stations, lines, how often they run, who can walk to one | `transit` |
| which neighbourhoods best match a wish list | `rank_cells` |
| where should I live (for a family, near the office) | `rank_cells` over the office's catchment, weighted by what the household wants nearby |
| where a group should meet; which office suits the staff | `best_location` |
| who wins each place between stores; trade a new store takes | `market_share` |
| which places each network reaches, and the gap nobody does | `coverage_overlap` |
| how many of my sites reach each area (accessibility heatmap) | `coverage_overlap` with `count_sites` |
| does a network meet a travel-time standard; who is left out | `network_adequacy` |
| which several sites to open together | `location_allocation` |
| a map | `make_map` |
| a table or file of a stored result | `export` |

Choices that come up often:

- **Huff or nearest** (`market_share`): Huff when stores differ in pull
  and people trade distance against it; nearest when people go to the
  closest one whatever it is, or for territories. When unsure, run both.
  `methods://huff` has the detail.
- **Lots of X, few Y** (many 25–40 year olds, few gyms): `coverage_overlap`
  with the competitors as the network and `ages` as demand, then
  `market_share` for a candidate site. `rank_cells` ranks by what is near,
  not by who lives there.
- **Adequacy or allocation**: `network_adequacy` audits a network against
  a standard and ranks single candidates; to choose several sites
  together, run `location_allocation` on its stored matrix
  (`methods://adequacy`, `methods://location-allocation`).

## Chain the stored ids

Each tool stores what it finds under a short id (`geo_…`, `area_…`,
`pois_…`, `points_…`, `matrix_…`, `cells_…` and others) and the next
tool takes the id; a `shape_…` polygon goes only to `make_map` and
`export`. Pass ids rather than copying coordinates or rows through the
conversation. A typical chain: `geocode` or `pois` gives an origin;
`isochrone` gives an `area_id` per ring; `area_data`, `pois`, `rank_cells`
and `combine` read the area; `make_map` and `export` show the results.
Each reply's closing line lists the ids it stored; `results://session`
lists the run's.

## Core or Custom

Core is the API docs' Fast endpoints, Custom their Regular ones. Leave the
time unset by default: the search runs on Core, a typical weekday, which is
right for catchments, territories, siting and coverage. A clock time is for
when the time of day changes the answer (a 9am arrival, a late train, a
timetabled trip): it switches to Custom, which honours it. "Peak", "rush
hour" and "a normal morning" are Core. The `bus`, `train`, `driving+train`
and `cycling+public_transport` modes, `walking_minutes`, `max_changes`,
`include_roads`, `avoid_roads`, and budgets past 180 minutes are Custom too:
asked for without a time, they bring the next weekday morning, and the reply
says so. A Core drive can't cross a continental European border: for one
that does, give a clock time. `route` is always Custom.

Every travel-time result names its tier and basis (time, traffic, population
source, settings in force); mention it only when it changes how a number
reads. Headline population is census residents where the country has a
census, else a modelled estimate; say which when quoting one.
