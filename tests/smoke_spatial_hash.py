"""Smoke tests for the CUDA spatial hash example."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = PROJECT_ROOT / "src" / "examples" / "spatial_hash_3d" / "run.py"


def run_example() -> dict[str, str]:
    completed = subprocess.run(
        [sys.executable, str(EXAMPLE)],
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
    values = run_example()

    require(values.get("backend") == "cuda", "spatial hash did not use CUDA")
    require(int(values["particles"]) == 64, "unexpected particle count")
    require(int(values["grid_cells"]) == 512, "unexpected grid cell count")
    require(int(values["cell_overflows"]) == 0, "cell buffer overflowed")
    require(int(values["neighbor_overflows"]) == 0, "neighbor buffer overflowed")

    min_neighbors = int(values["min_neighbors"])
    max_neighbors = int(values["max_neighbors"])
    avg_neighbors = float(values["avg_neighbors"])
    require(min_neighbors > 0, "default lattice should have neighbors")
    require(max_neighbors >= min_neighbors, "invalid neighbor range")
    require(math.isfinite(avg_neighbors), "average neighbor count is not finite")

    print("smoke_spatial_hash passed")
    print(f"min_neighbors {min_neighbors}")
    print(f"max_neighbors {max_neighbors}")
    print(f"avg_neighbors {avg_neighbors:.6f}")


if __name__ == "__main__":
    main()

