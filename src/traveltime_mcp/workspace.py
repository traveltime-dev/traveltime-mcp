"""Where a server run writes: `cache/` (stored results, kept across restarts so
their searches aren't repeated) and per-run `maps/` and `exports/`. Cache entries
older than `RETENTION_DAYS` are deleted at startup; maps and exports never are."""

from __future__ import annotations

import re
import time
from contextlib import suppress
from pathlib import Path

RETENTION_DAYS = 30
# The result store's own file names (`area_<16 hex>.json`, and its temp files), so
# a workspace pointed at an existing folder keeps that folder's files.
_CACHE_NAME = re.compile(r"\w+_[0-9a-f]{16}\.json(\.tmp)?")


class Workspace:
    def __init__(self, root: Path, run_id: str | None = None) -> None:
        self.root = root
        self.run_id = run_id or time.strftime("%Y%m%d-%H%M%S")
        self.cache_dir = root / "cache"
        self.place_names_path = root / "place-names.json"
        self.run_dir = root / "runs" / self.run_id
        self.maps_dir = self.run_dir / "maps"
        self.exports_dir = self.run_dir / "exports"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cutoff = time.time() - RETENTION_DAYS * 86400
        for entry in self.cache_dir.iterdir():
            # Another server sharing the workspace may delete the same entry first.
            with suppress(OSError):
                if _CACHE_NAME.fullmatch(entry.name) and entry.stat().st_mtime < cutoff:
                    entry.unlink()
