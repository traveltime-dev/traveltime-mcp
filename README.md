# TravelTime MCP

An [MCP](https://modelcontextprotocol.io) server that turns Claude into a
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

You need a TravelTime Application ID and API key from
[account.traveltime.com](https://account.traveltime.com). Basic is free;
commercial use needs a Production plan ([pricing](https://traveltime.com/pricing)).

Intel Macs aren't supported. Nor are claude.ai on the web and mobile: the server
runs on your computer.

### Claude desktop app

1. Download the desktop extension for your computer:
   - [Apple Silicon Mac](https://github.com/traveltime-dev/traveltime-mcp/releases/latest/download/traveltime-mcp-darwin-arm64.mcpb)
   - [x64 Windows](https://github.com/traveltime-dev/traveltime-mcp/releases/latest/download/traveltime-mcp-win32-x64.mcpb)
2. Open the file. If it doesn't open in Claude, go to **Settings → Desktop app**,
   click **Manage** next to **Extensions** and drag the file onto the page.
3. Click **Install**, enter your Application ID and API key, and click **Save**. On
   a Production plan, also enter the hits per minute in your Order.
4. Switch the extension from **Disabled** to **Enabled**.

You'll see a warning that the extension gets access to everything on your computer.
It's normal for an extension installed from a file.

It works in both the Chat and Code tabs. In Chat, files you attach don't reach the
server, so give your own points as a path on your computer instead.

### Claude Code CLI

Install the `traveltime` plugin. It brings the server and its
`location-intelligence` skill, which tells Claude which tool answers which question
and how to chain them. It runs on an Apple Silicon Mac, x64 Windows or Linux. You
need [Claude Code](https://claude.com/claude-code) and
[uv](https://docs.astral.sh/uv/getting-started/installation/), which the plugin uses
to run the server.

Start Claude Code by running `claude` in a terminal, including the one built into an
IDE such as VS Code or PyCharm. Then type these into Claude Code, one at a time:

```
/plugin marketplace add traveltime-dev/traveltime-mcp
```

```
/plugin install traveltime@traveltime-mcp
```

You'll see warnings such as "only add marketplaces you trust". They're normal for
any plugin that runs on your computer.

The install asks for your Application ID and API key and, on a Production plan, the
hits per minute in your Order. Your API key goes in Claude Code's credential store.
If it doesn't ask, type this into Claude Code, then restart it:

```
/plugin configure traveltime@traveltime-mcp
```

The first start can take a minute, because it downloads what the server needs,
including Python 3.13 if it's missing. If typing `/mcp` into Claude Code shows it
failed, reconnect it there.

To add only the server, without the skill, run this in your terminal instead:

```
claude mcp add traveltime-mcp --scope user -e TRAVELTIME_APP_ID=your-app-id -e TRAVELTIME_API_KEY=your-api-key -- uvx traveltime-mcp
```

Your keys are then kept in Claude Code's configuration.

## Check it works

Start a new conversation and type:

```
Use the traveltime-mcp about tool and tell me what it says.
```

It reports whether your keys are set and the TravelTime API and Data API are
reachable. Then try a real question:

```
How many 16 to 34 year olds live within a 30-minute drive of Manchester Piccadilly? Put it on a map.
```

The map is saved as an HTML file in `~/traveltime-mcp-workspace`, to open in your
browser. The desktop app's Code tab also draws it under the tool call; if it starts
collapsed, click the eye on the widget's header, *Show widgets from this connector*.

## Troubleshooting

**Claude can't find the TravelTime tools in the desktop app**

- Check the extension is enabled. Go to **Settings → Desktop app**, click **Manage**
  next to **Extensions**, open **TravelTime Location Intelligence** and make sure the
  switch says **Enabled**.
- If it's already enabled, quit Claude completely, reopen it and start a new
  conversation.

## Upgrading

- **Claude desktop app**: download the newest extension and open it.
- **Plugin**: type `/plugin` into Claude Code, open the **Installed** tab, select
  `traveltime` and choose **Update now**. To have it update itself, open the
  **Marketplaces** tab, select `traveltime-mcp` and choose **Enable auto-update**.
- **Server without the plugin**: run `uvx traveltime-mcp@latest` once in your
  terminal and stop it with Ctrl+C.

## Configuration

The desktop extension and the plugin ask for the keys and both rate limits when
you install them. With the server alone, set them as environment variables.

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
[workspace folder](#output-layout). See TravelTime's
[privacy policy](https://traveltime.com/privacy-policy).

## Support

Email [support@traveltime.com](mailto:support@traveltime.com). Documentation:
[docs.traveltime.com/mcp](https://docs.traveltime.com/mcp).

## Licence

MIT, see [LICENSE](LICENSE).
