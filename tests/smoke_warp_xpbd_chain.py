"""Smoke test for the CUDA NVIDIA Warp XPBD chain backend."""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = PROJECT_ROOT / "src" / "examples" / "warp_xpbd_chain_3d" / "run.py"


def run_chain(compliance: str) -> dict[str, str]:
    completed = subprocess.run(
        [
            sys.executable,
            str(EXAMPLE),
            "--compliance",
            compliance,
            "--steps",
            "120",
            "--iterations",
            "20",
        ],
        cwd=PROJECT_ROOT,
        check=True,
        text=True,
        capture_output=True,
    )
    values: dict[str, str] = {}
    for line in completed.stdout.splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) == 2:
            values[parts[0]] = parts[1]
    return values


def main() -> None:
    stiff = run_chain("1e-9")
    soft = run_chain("1e-3")
    assert stiff.get("backend", "").startswith("cuda:")
    assert soft.get("backend", "").startswith("cuda:")
    assert int(stiff["particles"]) == 16
    assert int(stiff["constraints"]) == 15
    stiff_error = float(stiff["max_distance_error"])
    soft_error = float(soft["max_distance_error"])
    assert math.isfinite(stiff_error)
    assert math.isfinite(soft_error)
    assert soft_error > stiff_error
    print("smoke_warp_xpbd_chain passed")
    print(f"stiff_error {stiff_error:.6e}")
    print(f"soft_error {soft_error:.6e}")


if __name__ == "__main__":
    main()
