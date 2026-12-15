# TravelTime MCP

An [MCP](https://modelcontextprotocol.io) server that turns Claude Code into a
location-intelligence analyst on top of the [TravelTime](https://traveltime.com)
API and Data API. Ask in plain language and get measured travel times, counted
populations, stored results the next question builds on, and interactive maps.
It runs on your machine, against your own TravelTime keys.

## Questions it answers

- "Who lives within a 15-minute walk of this site: how many, what ages, what incomes?"
- "Which of our depots is nearest for each address in this spreadsheet?"
- "Where should we open our next store, and how much trade would it take from our others?"
- "Which of these three offices gives our staff the shortest commutes?"
- "Does our GP network meet a 20-minute access standard across the county?"

## Install

Claude Code is the recommended client: it's what the server is built and tested
for. You need a TravelTime Application ID and API key from
[account.traveltime.com](https://account.traveltime.com), and for Claude Code,
[uv](https://docs.astral.sh/uv/getting-started/installation/). Basic is free;
commercial use needs a Production plan ([pricing](https://traveltime.com/pricing)).

Apple Silicon Macs, x64 Windows and Linux are supported; Intel Macs aren't. The
official MCP Python SDK needs `cryptography`, which stopped publishing Intel Mac
builds in 49.0.0: the last release with one (48.0.1) has open security
advisories, and a newer one would have to be compiled from source on an Intel Mac.

### Claude Code: the plugin

The plugin brings the server and its `location-intelligence` skill, and asks for
your keys (kept in the OS keychain). Install it in either place:

- **Claude desktop app** (for its Code tab): go to Settings → Plugins → Add →
  Marketplace, enter `traveltime-dev/traveltime-mcp`, then choose *Add to this
  computer*.
- **Terminal**: start Claude Code with `claude`, then type these at its prompt,
  not your shell's:

  ```
  /plugin marketplace add traveltime-dev/traveltime-mcp
  /plugin install traveltime@traveltime-mcp
  ```

Warnings such as "Only add marketplaces you trust", "may include components that
run code" or "Unknown developer" are normal for a third-party plugin that runs a
server on your computer.

Its first start downloads the server's dependencies, and Python 3.13 if it's
missing, which can take a minute; if `/mcp` then shows the server failed,
reconnect it there.

### Claude Code: the server alone

Without the skill, and with your keys in Claude Code's configuration. Run this in
your shell:

```
claude mcp add traveltime-mcp -e TRAVELTIME_APP_ID=your-app-id -e TRAVELTIME_API_KEY=your-api-key -- uvx traveltime-mcp
```

### Without Claude Code: the desktop bundle

Plugins don't work in the Claude desktop app's Chat tab, so it has a bundle
instead. On an Apple Silicon Mac or x64 Windows, download the `.mcpb` for your OS
from the newest [release](https://github.com/traveltime-dev/traveltime-mcp/releases)
and open it.

Files you attach to the chat don't reach the server, so give your own points as
a path on your computer instead. Maps and exports are saved to your workspace
folder for you to open. claude.ai on the web and mobile aren't supported: the
server runs on your computer.

### Keys and checking the setup

Started without keys in a client that can open links, the server opens a page
on your computer to enter them. They are saved as plain JSON to
`~/.config/traveltime-mcp/credentials.json`, readable by your account alone on
macOS and Linux; delete it and restart Claude to be asked again.

To check, ask: *"Use the traveltime-mcp `about` tool and tell me what it says."*
It reports whether your keys are set, and whether the TravelTime API and the
Data API are reachable.

In the Claude desktop app's Code tab, `make_map` also draws its map under the
tool call. If it starts collapsed, click the eye on the widget's header, *Show
widgets from this connector*, to show this connector's widgets.

### Upgrading

The plugin doesn't update itself unless you turn that on.

- **Plugin, desktop app**: Settings → Plugins → TravelTime Location Intelligence
  → Update.
- **Plugin, terminal**: in Claude Code, `/plugin` → Installed → traveltime →
  Update now; or in your shell, `claude plugin update traveltime@traveltime-mcp`.
  Restart Claude Code to apply it.
- **Plugin, automatically**: in Claude Code in a terminal, `/plugin` →
  Marketplaces → traveltime-mcp → Enable auto-update.
- **Server alone**: uv keeps the release it downloads first; to move to the
  newest, run `uvx traveltime-mcp@latest` once in your shell and stop it with
  Ctrl+C.
- **Desktop bundle**: download the newer `.mcpb` and open it.

## Configuration

| Variable | Purpose |
|---|---|
| `TRAVELTIME_APP_ID`, `TRAVELTIME_API_KEY` | Your TravelTime keys (required) |
| `TRAVELTIME_HPM` | Your key's hits per minute, which paces searches (default 120, the Basic plan's limit; on Production, your Order's figure) |
| `TRAVELTIME_DATA_API_HPM` | Your key's Data API requests per minute (default 120); lower it when several servers share a key |
| `TRAVELTIME_MCP_WORKSPACE` | Where results, maps and exports go (default `~/traveltime-mcp-workspace`) |

A hit is one isochrone, route or H3 search, or one point on the side of a matrix
that is searched: the shorter list without a clock time, or the end the clock
time is set for (the start for a departure, the end for an arrival). Population,
demographics, POIs, transit and environmental data come from the
[Data API](https://docs.traveltime.com/data) for the countries on its
[coverage page](https://docs.traveltime.com/data/coverage).

## Tools

| Tool | Answers |
|---|---|
| `about` | What this server is, and whether keys, the TravelTime API and the Data API work |
| `geocode` | Where an address, place or postcode is; a whole file of them |
| `pois` | Places near a point or in an area, by category, brand or name |
| `transit` | Stations and lines: nearest, in an area, how often, coverage |
| `isochrone` | Everywhere within a travel time, with the people who live there; or a polygon |
| `divisions` | An admin area (county, ward, state…) as cells to analyse |
| `combine` | Union, intersection or difference of stored areas, or your own cells |
| `area_data` | An area's population, demographics, POIs, transit, environment, green space |
| `rank_cells` | The cells of an area that best meet your walk-time criteria |
| `travel_time_matrix` | Travel times between two point lists; nearest per point |
| `route` | A door-to-door journey with its legs |
| `location_allocation` | Which sites to open to serve demand best |
| `market_share` | Who each store wins, and what a new one would take |
| `coverage_overlap` | Who is covered by which networks, and who by none |
| `best_location` | The fairest or quickest place for a group to meet or work |
| `network_adequacy` | Whether a network meets a travel-time standard, and what fixes it |
| `make_map` | An interactive map of stored results |
| `export` | A stored result as a table, CSV, Excel or GeoJSON |

## Output layout

```
~/traveltime-mcp-workspace/
├── cache/                 # stored results, kept 30 days so restarts repeat no searches
├── place-names.json       # cell names already looked up
└── runs/<timestamp>/
    ├── maps/              # make_map HTML, one file per map
    └── exports/           # export CSV / Excel / GeoJSON
```

Maps and exports are never deleted. A map is one HTML file that opens in any
browser; it fetches basemap tiles from TravelTime with your (non-secret) app id.

## What it sends and fetches

It runs on your machine and talks only to TravelTime's APIs, with your keys.
No telemetry. Files you give it are read locally, and results stay in the
workspace folder below. See TravelTime's
[privacy policy](https://traveltime.com/privacy-policy).

## Support

Email [support@traveltime.com](mailto:support@traveltime.com). Documentation:
[docs.traveltime.com](https://docs.traveltime.com).

## Licence

MIT, see [LICENSE](LICENSE).
