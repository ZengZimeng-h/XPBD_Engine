"""Smoke test for the Warp CUDA XPBD/PBF fluid slice."""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = PROJECT_ROOT / "src" / "examples" / "warp_fluid_box_3d" / "run.py"


def main() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            str(EXAMPLE),
            "--steps",
            "40",
            "--fluid-viscosity",
            "5000",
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
    assert values["backend"].startswith("cuda:")
    assert int(values["particles"]) == 288
    assert int(values["contact_overflows"]) == 0
    assert math.isfinite(float(values["avg_density_error"]))
    assert math.isfinite(float(values["max_density_violation"]))
    assert int(values["boundary_particles"]) > 0
    assert math.isclose(float(values["density_damping_beta"]), 5000.0)
    assert math.isclose(float(values["fluid_viscosity_alias"]), 5000.0)
    assert float(values["avg_density_error"]) < 0.25
    assert float(values["min_y"]) >= 0.0259
    assert float(values["max_y"]) <= 1.3241
    assert float(values["max_boundary_violation"]) < 1.0e-4
    print("smoke_warp_fluid_box passed")


if __name__ == "__main__":
    main()
