"""The plugins run this file, which puts src/ on the import path without installing the project."""

import sys
from pathlib import Path

# Python leaves the script's folder off the path under PYTHONSAFEPATH.
sys.path.insert(0, str(Path(__file__).parent))

from traveltime_mcp.server import main

main()
