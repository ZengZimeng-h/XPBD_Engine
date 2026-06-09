"""Smoke test for cup.glb converted to a tetrahedral shell cup."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = (
    PROJECT_ROOT
    / "src"
    / "examples"
    / "asset_tetrahedral_shell_cup_water_3d"
    / "run.py"
)


def run_example() -> dict[str, str]:
    completed = subprocess.run(
        [
            sys.executable,
            str(EXAMPLE),
            "--asset-scale",
            "0.24",
            "--voxel-pitch",
            "0.07",
            "--fluid-nx",
            "4",
            "--fluid-ny",
            "3",
            "--fluid-nz",
            "4",
            "--fluid-spacing",
            "0.035",
            "--fluid-radius",
            "0.021",
            "--solid-radius",
            "0.052",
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


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def main() -> None:
    values = run_example()

    require(values.get("backend") == "cuda", "example did not use CUDA")
    require(
        values.get("cup_model") == "asset_peeled_shell_tetrahedral_hard_cup_3d",
        "cup did not report asset tetrahedral shell model",
    )
    require(
        values.get("constraint_model") == "tetrahedral_fem_strain_3d",
        "cup did not use tetrahedral FEM strain constraints",
    )
    require(int(values["cup_particles"]) == 302, "unexpected cup particle count")
    require(int(values["fluid_particles"]) == 48, "unexpected fluid particle count")
    require(
        int(values["tetrahedral_strain_constraints"]) == 864,
        "unexpected tetrahedral strain count",
    )
    require(int(values["triangle_strain_constraints"]) == 0, "asset cup should not use triangles")
    require(int(values["distance_constraints"]) == 0, "asset shell should not use distances")
    require(
        int(values["shape_matching_constraints"]) == 0,
        "asset shell should not use shape matching",
    )
    require(
        int(values["fluid_in_asset_bounds_particles"]) == 48,
        "water should remain inside the asset cup bounds",
    )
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
    require(fixed < 1.0e-6, "fixed shell bottom moved")
    require(mobile < 5.0e-3, "hard asset shell deformed too much")
    require(fluid_min_y > 0.16, "fluid leaked below the asset cup cavity")
    require(fluid_max_y < 0.35, "fluid rose too far above the initial asset cup water block")

    print("smoke_asset_tetrahedral_shell_cup_water_3d passed")
    print(f"cup_mobile_max_displacement {mobile:.9e}")
    print(f"fluid_min_y {fluid_min_y:.9e}")
    print(f"fluid_max_y {fluid_max_y:.9e}")


if __name__ == "__main__":
    main()
