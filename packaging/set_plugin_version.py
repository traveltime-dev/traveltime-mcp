"""Moves both plugins to a released version: the Release workflow runs this on
main and opens a PR with the result.

usage, from the repo root: python3 packaging/set_plugin_version.py <version>
"""

import json
import sys
from pathlib import Path

MANIFESTS = (Path(".claude-plugin/plugin.json"), Path(".codex-plugin/plugin.json"))


def main(version: str) -> None:
    for path in MANIFESTS:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["version"] = version
        path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
