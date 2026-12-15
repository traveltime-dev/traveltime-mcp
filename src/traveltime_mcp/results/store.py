from __future__ import annotations

import json
import secrets
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from traveltime_mcp.errors import InputError
from traveltime_mcp.results.records import AnyRecord, Area, Cells, Record, RecordType, Shape

# Bump on any change to a record's fields: a cache file written to an older
# shape must read as absent.
_SCHEMA = 8

R = TypeVar("R", bound=Record)


class Stored(BaseModel):
    id: str
    summary: str
    record: AnyRecord
    schema_version: int = _SCHEMA


class ResultStore:
    """Results kept under short ids, mirrored to `cache_dir` so a restart
    neither loses them nor repeats the searches that made them."""

    def __init__(self, cache_dir: Path) -> None:
        self._cache_dir = cache_dir
        self._mem: dict[str, Stored] = {}
        self._session: list[Stored] = []

    def put(self, record: RecordType, summary: str) -> str:
        kind = record.kind
        # The cache is shared across processes and overwritten blindly, so the
        # id's width is all that keeps two results apart.
        stored = Stored.model_validate(
            {"id": f"{kind}_{secrets.token_hex(8)}", "summary": summary, "record": record}
        )
        self._mem[stored.id] = stored
        self._session.append(stored)
        path = self._cache_dir / f"{stored.id}.json"
        # Same directory as the target, so the replace is atomic.
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(stored.model_dump_json(), encoding="utf-8")
        tmp.replace(path)
        return stored.id

    def get(self, ref: str) -> Stored | None:
        """The result `ref` names, or None. `cells_…/<group>` is that result
        narrowed to the one group it names (by id or name)."""
        result_id, _, group = ref.partition("/")
        stored = self._load(result_id)
        if stored is None or not group:
            return stored
        record = stored.record
        picked = record.find(group) if isinstance(record, Cells) else []
        if len(picked) != 1:
            return None
        narrowed = record.model_copy(update={"groups": tuple(picked)})
        return stored.model_copy(update={"id": ref, "record": narrowed})

    def _load(self, result_id: str) -> Stored | None:
        if result_id in self._mem:
            return self._mem[result_id]
        # Ids are caller-supplied: only well-formed ones may touch the disk.
        if not result_id.replace("_", "").isalnum():
            return None
        try:
            raw = json.loads((self._cache_dir / f"{result_id}.json").read_text(encoding="utf-8"))
            if raw.get("schema_version") != _SCHEMA:
                return None
            stored = Stored.model_validate(raw)
        except (OSError, ValueError, AttributeError, ValidationError):
            return None
        self._mem[result_id] = stored
        return stored

    def list_session(self) -> list[Stored]:
        """This run's results, newest first; earlier runs' still resolve by id."""
        return self._session[::-1]

    def stored(self, ref: str) -> Stored:
        """The result `ref` names, refused when there is none."""
        stored = self.get(ref)
        if stored is None:
            raise InputError(
                f"No stored result with id {ref!r}. Read the results://session resource "
                "to list this run's stored ids."
            )
        return stored

    def require(self, ref: str, kind: type[R]) -> R:
        stored = self.stored(ref)
        if not isinstance(stored.record, kind):
            wanted = kind.model_fields["kind"].default
            raise InputError(f"Result {ref!r} is a {stored.record.kind}, expected {wanted}.")
        return stored.record

    def require_area(self, ref: str) -> Area:
        """`ref` as an area: an `area_` as stored, or a `cells_` result read as
        one — `cells_…/<group>` for one group (by id or name), the bare id
        for the union of its groups."""
        result_id, _, group = ref.partition("/")
        stored = self.get(result_id)
        record = stored.record if stored is not None else None
        if isinstance(record, Shape):
            raise InputError(
                f"Result {ref!r} is a polygon shape, which joins no data and cannot stand "
                "in for an area. Run `isochrone` with output='cells' for an area_id"
                + (" (keeping `bands_metres`)" if record.metres is not None else "")
                + "; `make_map` and `export` take the shape."
            )
        if not isinstance(record, Cells):
            if group:
                kind = record.kind if record is not None else "missing"
                raise InputError(
                    f"Result {result_id!r} is a {kind}; only a `cells_` result has groups to pick with '/'."
                )
            return self.require(result_id, Area)
        picked = None
        if group:
            found = record.find(group)
            if len(found) != 1:
                named = found or list(record.groups)
                listed = ", ".join(f"`{g.name}` (`{result_id}/{g.id}`)" for g in named[:8])
                if len(named) > 8:
                    listed += f" and {len(named) - 8} more"
                raise InputError(
                    f"{group!r} names {len(found)} groups of `{result_id}`, so pick one by id: {listed}."
                    if found
                    else f"`{result_id}` has no group {group!r}. Its groups: "
                    f"{listed or 'none'}; `{result_id}` alone reads all of them."
                )
            picked = tuple(found)
        area = record.as_area(picked)
        if not area.cells:
            raise InputError(f"`{ref}` holds no cells, so there is no area to read.")
        return area
