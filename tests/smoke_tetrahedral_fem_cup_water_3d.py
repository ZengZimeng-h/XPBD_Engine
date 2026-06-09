"""Smoke test for the 3D tetrahedral-FEM elastic cup water example."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = PROJECT_ROOT / "src" / "examples" / "tetrahedral_fem_cup_water_3d" / "run.py"


def run_example() -> dict[str, str]:
    command = [
        sys.executable,
        str(EXAMPLE),
        "--steps",
        "10",
        "--cup-segments-x",
        "5",
        "--cup-segments-z",
        "5",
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

    require(values.get("backend") == "cuda", "example did not use CUDA")
    require(
        values.get("cup_model") == "tetrahedral_fem_strain_3d",
        "cup did not report tetrahedral FEM model",
    )
    require(int(values["cup_particles"]) == 296, "unexpected cup particle count")
    require(int(values["fluid_particles"]) == 75, "unexpected fluid particle count")
    require(
        int(values["tetrahedral_strain_constraints"]) == 822,
        "unexpected tetrahedron count",
    )
    require(int(values["triangle_strain_constraints"]) == 0, "3D cup should not use triangles")
    require(int(values["distance_constraints"]) == 0, "FEM cup should not use distance constraints")
    require(
        int(values["shape_matching_constraints"]) == 0,
        "FEM cup should not use shape matching",
    )
    require(int(values["fluid_in_cup_particles"]) >= 70, "too much water escaped the cup")
    require(int(values["max_pair_contacts_seen"]) > 0, "fluid-cup contacts were not generated")
    require(int(values["pair_contact_overflows"]) == 0, "pair contact buffer overflowed")
    require(int(values["cell_overflows"]) == 0, "spatial hash cell buffer overflowed")
    require(int(values["neighbor_overflows"]) == 0, "spatial hash neighbor buffer overflowed")

    for key in (
        "avg_density_error",
        "fluid_min_y",
        "fluid_max_y",
        "cup_fixed_max_displacement",
        "cup_mobile_max_displacement",
        "max_pair_contact_violation",
    ):
        require(math.isfinite(float(values[key])), f"{key} is not finite")

    fixed = float(values["cup_fixed_max_displacement"])
    mobile = float(values["cup_mobile_max_displacement"])
    fluid_min_y = float(values["fluid_min_y"])
    fluid_max_y = float(values["fluid_max_y"])
    require(fixed < 1.0e-6, "fixed cup bottom moved")
    require(mobile > 0.0, "cup wall did not deform")
    require(fluid_min_y > 0.16, "fluid penetrated through the cup bottom")
    require(fluid_max_y < 1.45, "fluid rose above the enlarged cup too far")

    print("smoke_tetrahedral_fem_cup_water_3d passed")
    print(f"cup_mobile_max_displacement {mobile:.9e}")
    print(f"fluid_min_y {fluid_min_y:.9e}")
    print(f"fluid_max_y {fluid_max_y:.9e}")


if __name__ == "__main__":
    main()
