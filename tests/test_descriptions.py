"""Every registered tool's description reaches the model whole and filled in."""

from __future__ import annotations

import re

# Claude Code cuts a description here, so whatever follows never reaches the model.
CEILING = 2_048
# A `{name}` left unfilled; a point form such as `{geo_id}` sits in backticks.
_PLACEHOLDER = re.compile(r"(?<!`)\{[a-z_]+\}(?!`)")


async def test_every_description_fits_and_has_no_unfilled_placeholder(server):
    tools = await server.list_tools()
    assert tools
    over = {t.name: len(t.description or "") for t in tools if len(t.description or "") > CEILING}
    assert not over, f"past {CEILING:,} characters: {over}"
    left = {t.name: found for t in tools if (found := _PLACEHOLDER.findall(t.description or ""))}
    assert not left, left
