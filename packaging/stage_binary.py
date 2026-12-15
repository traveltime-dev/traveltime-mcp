"""Stages a Claude Desktop bundle for this platform: the PyInstaller build of
the server beside manifest.json, set to this platform's executable and the
built package's version.

usage: python packaging/stage_binary.py <PyInstaller build folder> <stage folder>
"""

import json
import shutil
import sys
from importlib.metadata import distributions
from pathlib import Path

ROOT = Path(__file__).parents[1]


def main(build: Path, stage: Path) -> None:
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    if sys.platform == "win32":
        server = manifest["server"]
        server["entry_point"] += ".exe"
        server["mcp_config"]["command"] += ".exe"
    # The executable runs on the OS it was built on, with Python inside it.
    manifest["compatibility"] = {"platforms": [sys.platform]}
    shutil.copytree(build, stage / "server")
    # A data file the build left out fails only when a tool reads it, and a
    # missing time zone database falls back to UTC without failing at all.
    bundled = stage / "server" / "_internal"
    wanted = [
        f.relative_to(ROOT / "src")
        for f in (ROOT / "src" / "traveltime_mcp").rglob("*")
        if f.is_file() and f.suffix not in (".py", ".pyc")
    ] + [Path("tzdata/zoneinfo/Europe/London")]
    if missing := [str(f) for f in wanted if not (bundled / f).is_file()]:
        sys.exit(f"The build left out: {', '.join(missing)}")
    (built,) = distributions(name="traveltime-mcp", path=[str(bundled)])
    manifest["version"] = built.version
    shutil.copy(ROOT / "LICENSE", stage)
    (stage / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
