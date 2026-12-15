"""Environment-derived server configuration.

Secrets and settings come from the process environment, set by the MCP client
that spawns this server. No `.env` files. The one exception: the TravelTime keys
a user entered on the key page (`key_page`), which replace both keys when the
environment lacks either.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

# A Basic key's current hits-per-minute limit; Production keys carry their own.
DEFAULT_TRAVELTIME_HPM = 120
# Where the key page saves the TravelTime keys; readable by the user alone.
CREDENTIALS_PATH = Path.home() / ".config" / "traveltime-mcp" / "credentials.json"
# The running server holds the keys it was given, so re-entering them takes a
# restart as well as deleting the file.
REENTER_KEYS = (
    "If you entered the keys on the key page, they are saved in "
    f"~/{CREDENTIALS_PATH.relative_to(Path.home()).as_posix()}: delete that file and "
    "restart your client to be asked again. Keys set in the client's settings "
    "take precedence over it."
)


def _resolved(name: str) -> str | None:
    """MCP clients that don't do shell expansion pass the literal `${VAR}`
    placeholder through, which would otherwise read as a valid credential and
    surface as an opaque 401 from the first API call."""
    value = os.environ.get(name, "").strip()
    if not value or (value.startswith("${") and value.endswith("}")):
        return None
    return value


def _hpm() -> int:
    raw = _resolved("TRAVELTIME_HPM")
    if raw is None:
        return DEFAULT_TRAVELTIME_HPM
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if not (math.isfinite(value) and value >= 1):
        raise ValueError(f"TRAVELTIME_HPM must be your key's hits per minute, at least 1; got {raw!r}.")
    # The Desktop bundle's number field accepts decimals.
    return int(value)


def _data_api_hpm() -> float | None:
    """TRAVELTIME_DATA_API_HPM, or None to keep the client's default."""
    raw = _resolved("TRAVELTIME_DATA_API_HPM")
    if raw is None:
        return None
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if not (math.isfinite(value) and value > 0):
        raise ValueError(
            f"TRAVELTIME_DATA_API_HPM must be your key's Data API requests per minute, above 0; got {raw!r}."
        )
    return value


@dataclass(frozen=True)
class Config:
    traveltime_app_id: str | None
    traveltime_api_key: str | None
    workspace: Path
    traveltime_hpm: int = DEFAULT_TRAVELTIME_HPM
    # None keeps the client's default (DEFAULT_HPM).
    data_api_hpm: float | None = None

    @property
    def has_traveltime(self) -> bool:
        return bool(self.traveltime_app_id and self.traveltime_api_key)


def saved_keys() -> tuple[str, str] | None:
    """The TravelTime App ID and API key the key page saved, if it has."""
    try:
        saved = json.loads(CREDENTIALS_PATH.read_text(encoding="utf-8"))
        return saved["app_id"], saved["api_key"]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def load_config() -> Config:
    workspace = os.environ.get("TRAVELTIME_MCP_WORKSPACE")
    workspace_path = Path(workspace).expanduser() if workspace else Path.home() / "traveltime-mcp-workspace"
    app_id, api_key = _resolved("TRAVELTIME_APP_ID"), _resolved("TRAVELTIME_API_KEY")
    if not (app_id and api_key) and (saved := saved_keys()):
        app_id, api_key = saved
    return Config(
        traveltime_app_id=app_id,
        traveltime_api_key=api_key,
        workspace=workspace_path,
        traveltime_hpm=_hpm(),
        data_api_hpm=_data_api_hpm(),
    )
