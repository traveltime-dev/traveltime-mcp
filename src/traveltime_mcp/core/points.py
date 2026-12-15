from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Point:
    """A place an analysis starts from or measures to. `source` says where it
    came from (`geo:<id>`, `poi:<id>`, `file:<path>#<sheet>#<row>`,
    `points:<id>#<point id>`); `extra` holds a file's other columns."""

    lat: float
    lng: float
    id: str | None = None
    name: str | None = None
    source: str | None = None
    weight: float | None = None
    size: float | None = None
    capacity: float | None = None
    attractiveness: float | None = None
    rank: float | None = None
    extra: Mapping[str, str | float | int] = field(default_factory=dict)
