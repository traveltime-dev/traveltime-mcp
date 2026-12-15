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

## Requirements

- **[Claude Code](https://claude.com/claude-code)**, or the
  **[Claude desktop app](https://claude.com/download)**, which includes it in its
  Code tab. It's what the server is built and tested for.
- **[uv](https://docs.astral.sh/uv/getting-started/installation/)**, which runs
  the server.
- **An Apple Silicon Mac, x64 Windows or Linux.** Intel Macs aren't supported.
- **A TravelTime Application ID and API key** from
  [account.traveltime.com](https://account.traveltime.com). Basic is free;
  commercial use needs a Production plan ([pricing](https://traveltime.com/pricing)).

## Install the plugin

The plugin brings the server and its `location-intelligence` skill, which tells
Claude which tool answers which question.

**In the Claude desktop app**, go to **Settings → Plugins → Add → Marketplace**,
enter `traveltime-dev/traveltime-mcp`, then choose **Add to this computer**.

**In a terminal or IDE**, start Claude Code by running `claude`, then type these
into Claude Code, one at a time:

```
/plugin marketplace add traveltime-dev/traveltime-mcp
/plugin install traveltime@traveltime-mcp
```

You'll see warnings such as "only add marketplaces you trust" and "Unknown
developer". They're normal for any plugin that runs on your computer.

The install asks for your keys and keeps them in the OS keychain. The first start
downloads what the server needs, which can take a minute; if typing `/mcp` into
Claude Code then shows it failed, reconnect it there.

## Check it works

Start a new conversation in Claude Code and type:

```
Use the traveltime-mcp about tool and tell me what it says.
```

It reports whether your keys are set and the TravelTime API and Data API are
reachable. Then try a real question:

```
How many 16 to 34 year olds live within a 30-minute drive of Manchester Piccadilly? Put it on a map.
```

In the desktop app's Code tab the map is drawn under the tool call; if it starts
collapsed, click the eye on the widget's header, *Show widgets from this
connector*. In a terminal or IDE it's saved as an HTML file to open in your browser.

## Upgrading

The plugin doesn't update by itself. To update it:

- **In the Claude desktop app**, open **Settings → Plugins**, select **TravelTime
  Location Intelligence** and click **Update**.
- **In a terminal or IDE**, type `/plugin` into Claude Code, open the
  **Installed** tab, select `traveltime` and choose **Update now**.

To have it update itself, type `/plugin` into Claude Code in a terminal, open the
**Marketplaces** tab, select `traveltime-mcp` and choose **Enable auto-update**.

## Other ways to install

### Without Claude Code: the Chat tab

The server also works in the Chat tab of the Claude desktop app, on an Apple
Silicon Mac or x64 Windows. Plugins don't work there, so it comes as a separate
bundle, with no skill and no need for uv. Download the `.mcpb` for your computer
from the newest [release](https://github.com/traveltime-dev/traveltime-mcp/releases)
and open it. To upgrade, do the same with the newer one.

Files you attach to the chat don't reach the server, so give your own points as a
path on your computer instead. Maps and exports are saved to your workspace folder.

claude.ai on the web and mobile aren't supported: the server runs on your computer.

### The server without the plugin

To add only the server to Claude Code, without the skill, run this in your
terminal:

```
claude mcp add traveltime-mcp -e TRAVELTIME_APP_ID=your-app-id -e TRAVELTIME_API_KEY=your-api-key -- uvx traveltime-mcp
```

Your keys are kept in Claude Code's configuration. To upgrade, run
`uvx traveltime-mcp@latest` once in your terminal and stop it with Ctrl+C.

## Configuration

| Variable | Purpose |
|---|---|
| `TRAVELTIME_APP_ID`, `TRAVELTIME_API_KEY` | Your TravelTime keys (required) |
| `TRAVELTIME_HPM` | Your key's hits per minute, which paces searches (default 120, the Basic plan's limit; on Production, your Order's figure) |
| `TRAVELTIME_DATA_API_HPM` | Your key's Data API requests per minute (default 120); lower it when several servers share a key |
| `TRAVELTIME_MCP_WORKSPACE` | Where results, maps and exports go (default `~/traveltime-mcp-workspace`) |

Started without keys in a client that can open links, the server opens a page
on your computer to enter them. They are saved as plain JSON to
`~/.config/traveltime-mcp/credentials.json`, readable by your account alone on
macOS and Linux; delete it and restart Claude to be asked again.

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
