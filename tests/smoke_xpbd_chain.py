"""Smoke tests for the CUDA XPBD chain example."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = PROJECT_ROOT / "src" / "examples" / "xpbd_chain_3d" / "run.py"


def run_chain(compliance: str) -> dict[str, str]:
    command = [
        sys.executable,
        str(EXAMPLE),
        "--compliance",
        compliance,
        "--steps",
        "120",
        "--iterations",
        "20",
    ]
    completed = subprocess.run(
        command,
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


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def main() -> None:
    stiff = run_chain("1e-9")
    soft = run_chain("1e-3")

    require(stiff.get("backend") == "cuda", "stiff run did not use CUDA")
    require(soft.get("backend") == "cuda", "soft run did not use CUDA")
    require(int(stiff["particles"]) == 16, "unexpected particle count")
    require(int(stiff["constraints"]) == 15, "unexpected constraint count")

    stiff_error = float(stiff["max_distance_error"])
    soft_error = float(soft["max_distance_error"])
    require(math.isfinite(stiff_error), "stiff distance error is not finite")
    require(math.isfinite(soft_error), "soft distance error is not finite")
    require(soft_error > stiff_error, "soft compliance should increase distance error")

    print("smoke_xpbd_chain passed")
    print(f"stiff_error {stiff_error:.6e}")
    print(f"soft_error {soft_error:.6e}")


if __name__ == "__main__":
    main()

