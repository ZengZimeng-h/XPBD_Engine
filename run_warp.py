"""Run an existing project Python entry point with the Warp scene backend."""

from __future__ import annotations

import os
from pathlib import Path
import runpy
import sys


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: python run_warp.py <script.py> [arguments...]")
    script = Path(sys.argv[1]).resolve()
    if not script.is_file() or script.suffix.lower() != ".py":
        raise SystemExit(f"Python entry point does not exist: {script}")
    os.environ["XPBD_BACKEND"] = "warp"
    sys.argv = [str(script), *sys.argv[2:]]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
