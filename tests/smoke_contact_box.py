"""Smoke test for the CUDA XPBD contact box example."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = PROJECT_ROOT / "src" / "examples" / "contact_box_3d" / "run.py"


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

    require(values.get("backend") == "cuda", "contact box did not use CUDA")
    require(int(values["particles"]) == 1, "unexpected particle count")
    require(int(values["max_contacts_seen"]) > 0, "contact was never generated")
    require(int(values["contact_overflows"]) == 0, "contact buffer overflowed")

    min_y = float(values["min_y"])
    bottom_violation = float(values["bottom_violation"])
    max_penetration_seen = float(values["max_penetration_seen"])
    require(math.isfinite(min_y), "min_y is not finite")
    require(math.isfinite(bottom_violation), "bottom violation is not finite")
    require(math.isfinite(max_penetration_seen), "max penetration is not finite")
    require(min_y >= 0.049999, "particle penetrated below the contact radius")
    require(bottom_violation < 1.0e-5, "bottom contact violation is too large")

    print("smoke_contact_box passed")
    print(f"min_y {min_y:.9f}")
    print(f"bottom_violation {bottom_violation:.9e}")
    print(f"max_penetration_seen {max_penetration_seen:.9e}")


if __name__ == "__main__":
    main()

