"""Write an Excel workbook: one tidy table per sheet, ready to hand on.

Each sheet has one header row (bold, frozen, filterable) and one row per
record, and nothing else, so it sorts, filters and pivots as it stands. What
the figures assumed and what each column means go on their own sheet rather
than in cells around the table.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Excel's own limits.
_MAX_ROWS = 1_048_575
_MAX_TITLE = 31
_BAD_TITLE = str.maketrans({c: " " for c in "[]:*?/\\"})
# Wider than this and a column of long text stops being readable anyway.
_MAX_WIDTH = 60


@dataclass
class Sheet:
    name: str
    header: list[str]
    rows: list[list[Any]]


def _title(name: str, taken: set[str]) -> str:
    base = name.translate(_BAD_TITLE).strip()[:_MAX_TITLE] or "sheet"
    title, n = base, 2
    while title.lower() in taken:
        suffix = f" ({n})"
        title, n = base[: _MAX_TITLE - len(suffix)] + suffix, n + 1
    taken.add(title.lower())
    return title


def _value(value: Any) -> Any:
    """What a cell can hold: lists joined as in the CSV export, the rest as is."""
    if isinstance(value, list | tuple):
        return "; ".join(str(v) for v in value)
    if isinstance(value, dict):
        return "; ".join(f"{k}: {v}" for k, v in value.items())
    return formula_safe(value)


def formula_safe(value: Any) -> Any:
    """A text that starts like a formula, quoted so a spreadsheet won't run it."""
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@") and not _numeric(value):
        return "'" + value
    return value


def _numeric(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def write_xlsx(path: Path, sheets: list[Sheet]) -> int:
    """Write `sheets` to `path`; returns the rows written across all of them.
    A sheet past Excel's row limit is cut there, and says so in its last row."""
    from openpyxl import Workbook
    from openpyxl.styles import Font
    from openpyxl.utils import get_column_letter

    book = Workbook(write_only=False)
    book.remove(book.active)
    taken: set[str] = set()
    written = 0
    bold = Font(bold=True)
    for sheet in sheets:
        ws = book.create_sheet(_title(sheet.name, taken))
        ws.append(sheet.header)
        for cell in ws[1]:
            cell.font = bold
        rows = sheet.rows[:_MAX_ROWS]
        widths = [len(str(h)) for h in sheet.header]
        for row in rows:
            values = [_value(v) for v in row]
            ws.append(values)
            for i, v in enumerate(values[: len(widths)]):
                widths[i] = max(widths[i], min(_MAX_WIDTH, len(str(v)) if v is not None else 0))
        if len(sheet.rows) > _MAX_ROWS:
            ws.append(
                [
                    f"… {len(sheet.rows) - _MAX_ROWS:,} more rows: past Excel's limit; "
                    "export as CSV for all of them"
                ]
            )
        written += len(rows)
        ws.freeze_panes = "A2"
        if sheet.header and rows:
            ws.auto_filter.ref = f"A1:{get_column_letter(len(sheet.header))}{len(rows) + 1}"
        for i, width in enumerate(widths, start=1):
            ws.column_dimensions[get_column_letter(i)].width = max(8, width + 2)
    path.parent.mkdir(parents=True, exist_ok=True)
    book.save(path)
    return written
