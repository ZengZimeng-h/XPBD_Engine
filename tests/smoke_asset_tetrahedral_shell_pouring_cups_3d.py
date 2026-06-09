"""Smoke test for tetrahedral-shell asset cups pouring fluid."""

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
    / "asset_tetrahedral_shell_pouring_cups_3d"
    / "run.py"
)


def run_example() -> dict[str, str]:
    completed = subprocess.run(
        [
            sys.executable,
            str(EXAMPLE),
            "--steps",
            "8",
            "--fluid-nx",
            "4",
            "--fluid-ny",
            "5",
            "--fluid-nz",
            "4",
            "--voxel-pitch",
            "0.07",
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
        values.get("cup_model") == "asset_tetrahedral_shell_fem_fixed_frame",
        "cup model mismatch",
    )
    require(
        values.get("pouring_algorithm") == "fixed_frame_tetrahedral_source_cup",
        "pouring algorithm mismatch",
    )
    require(
        values.get("constraint_model") == "tetrahedral_fem_strain_3d",
        "tetrahedral FEM constraints were not used",
    )
    require(int(values["pouring_cup_particles"]) > 0, "missing pouring cup particles")
    require(int(values["receiving_cup_particles"]) > 0, "missing receiving cup particles")
    require(int(values["fluid_particles"]) == 80, "unexpected fluid particle count")
    require(
        int(values["tetrahedral_strain_constraints"]) > 0,
        "tetrahedral constraints were not generated",
    )
    require(int(values["pair_contact_overflows"]) == 0, "pair contact buffer overflowed")
    require(int(values["cell_overflows"]) == 0, "spatial hash cell buffer overflowed")
    require(int(values["neighbor_overflows"]) == 0, "spatial hash neighbor buffer overflowed")

    for key in (
        "rest_density",
        "avg_density_error",
        "max_density_error",
        "max_pair_contact_violation",
        "fluid_min_y",
        "fluid_max_y",
    ):
        require(math.isfinite(float(values[key])), f"{key} is not finite")

    print("smoke_asset_tetrahedral_shell_pouring_cups_3d passed")
    print(f"fluid_min_y {float(values['fluid_min_y']):.9e}")
    print(f"fluid_max_y {float(values['fluid_max_y']):.9e}")


if __name__ == "__main__":
    main()
