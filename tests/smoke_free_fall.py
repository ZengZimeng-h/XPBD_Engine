"""Smoke test comparing free-fall simulation with analytic results."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = PROJECT_ROOT / "src" / "examples" / "free_fall_3d" / "run.py"


def run_example() -> dict[str, str]:
    completed = subprocess.run(
        [sys.executable, str(EXAMPLE), "--steps", "120", "--substeps", "1"],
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

    require(values.get("backend") == "cuda", "free fall did not use CUDA")
    discrete_error_y = float(values["discrete_error_y"])
    continuous_error_y = float(values["continuous_error_y"])
    discrete_error_vy = float(values["discrete_error_vy"])
    continuous_error_vy = float(values["continuous_error_vy"])

    require(math.isfinite(discrete_error_y), "discrete position error is not finite")
    require(math.isfinite(continuous_error_y), "continuous position error is not finite")
    require(math.isfinite(discrete_error_vy), "discrete velocity error is not finite")
    require(math.isfinite(continuous_error_vy), "continuous velocity error is not finite")
    require(discrete_error_y < 5.0e-4, "simulation should match semi-implicit Euler result")
    require(discrete_error_vy < 5.0e-4, "velocity should match discrete analytic result")
    require(continuous_error_y > discrete_error_y, "continuous error should expose time-step bias")

    print("smoke_free_fall passed")
    print(f"continuous_error_y {continuous_error_y:.9e}")
    print(f"discrete_error_y {discrete_error_y:.9e}")
    print(f"continuous_error_vy {continuous_error_vy:.9e}")
    print(f"discrete_error_vy {discrete_error_vy:.9e}")


if __name__ == "__main__":
    main()
