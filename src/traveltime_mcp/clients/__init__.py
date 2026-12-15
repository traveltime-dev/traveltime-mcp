from typing import Literal

# Roads a Custom drive can be told to avoid; the API takes `toll` alone
# (anything else is a 422). Only Custom applies it, so avoiding tolls is a
# Custom search.
AvoidRoad = Literal["toll"]

# What a client's `probe` answers for an API that is up but turning this key
# away for now: at its allowance, from this process or another sharing the key.
PROBE_BUSY = "busy (at this key's request allowance; try again shortly)"
