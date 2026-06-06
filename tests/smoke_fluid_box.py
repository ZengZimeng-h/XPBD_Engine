"""Smoke tests for the CUDA XPBD/PBF fluid box example."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = PROJECT_ROOT / "src" / "examples" / "fluid_box_3d" / "run.py"


def run_example() -> dict[str, str]:
    command = [
        sys.executable,
        str(EXAMPLE),
        "--steps",
        "60",
        "--iterations",
        "4",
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
    values = run_example()

    require(values.get("backend") == "cuda", "fluid box did not use CUDA")
    require(int(values["particles"]) == 125, "unexpected particle count")
    require(int(values["cell_overflows"]) == 0, "cell buffer overflowed")
    require(int(values["neighbor_overflows"]) == 0, "neighbor buffer overflowed")
    require(int(values["contact_overflows"]) == 0, "contact buffer overflowed")
    require(int(values["max_contacts_seen"]) > 0, "fluid should touch the box")

    rest_density = float(values["rest_density"])
    avg_density_error = float(values["avg_density_error"])
    max_density_error = float(values["max_density_error"])
    avg_density_violation = float(values["avg_density_violation"])
    max_density_violation = float(values["max_density_violation"])
    min_y = float(values["min_y"])
    max_y = float(values["max_y"])

    require(rest_density > 0.0, "rest density must be positive")
    require(math.isfinite(avg_density_error), "average density error is not finite")
    require(math.isfinite(max_density_error), "max density error is not finite")
    require(math.isfinite(avg_density_violation), "average density violation is not finite")
    require(math.isfinite(max_density_violation), "max density violation is not finite")
    require(0.034 <= min_y <= 1.0, "particles escaped below the box")
    require(0.0 <= max_y <= 0.966, "particles escaped above the box")

    print("smoke_fluid_box passed")
    print(f"rest_density {rest_density:.6f}")
    print(f"avg_density_error {avg_density_error:.6e}")
    print(f"max_density_error {max_density_error:.6e}")
    print(f"avg_density_violation {avg_density_violation:.6e}")
    print(f"max_density_violation {max_density_violation:.6e}")


if __name__ == "__main__":
    main()
