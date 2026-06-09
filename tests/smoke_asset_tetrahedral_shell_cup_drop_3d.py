"""Smoke test for a tetrahedral-shell asset cup dropped onto a floor."""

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
    / "asset_tetrahedral_shell_cup_drop_3d"
    / "run.py"
)


def run_example() -> dict[str, str]:
    completed = subprocess.run(
        [
            sys.executable,
            str(EXAMPLE),
            "--steps",
            "100",
            "--voxel-pitch",
            "0.07",
            "--contact-radius",
            "0.035",
            "--youngs-modulus",
            "3.0e5",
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
        values.get("cup_model") == "asset_peeled_shell_tetrahedral_elastic_cup_3d",
        "cup did not report the tetrahedral elastic asset model",
    )
    require(
        values.get("constraint_model") == "tetrahedral_fem_strain_3d",
        "cup did not use tetrahedral FEM constraints",
    )
    require(
        values.get("collision_model") == "static_box_floor_contact",
        "cup did not report floor contact",
    )
    require(int(values["cup_particles"]) == 302, "unexpected cup particle count")
    require(
        int(values["tetrahedral_strain_constraints"]) == 864,
        "unexpected tetrahedral strain count",
    )
    require(int(values["triangle_strain_constraints"]) == 0, "asset cup should not use triangles")
    require(int(values["distance_constraints"]) == 0, "asset cup should not use distances")
    require(
        int(values["shape_matching_constraints"]) == 0,
        "asset cup should not use shape matching",
    )
    require(int(values["max_static_contacts_seen"]) > 0, "floor contacts were not generated")
    require(int(values["static_contact_overflows"]) == 0, "static contact buffer overflowed")

    for key in (
        "cup_min_y",
        "cup_max_y",
        "cup_center_drop",
        "cup_max_displacement",
        "cup_mean_vy",
        "floor_violation",
    ):
        require(math.isfinite(float(values[key])), f"{key} is not finite")

    center_drop = float(values["cup_center_drop"])
    floor_violation = float(values["floor_violation"])
    require(center_drop > 0.20, "cup did not fall far enough")
    require(floor_violation < 2.0e-2, "cup penetrated the floor too far")

    print("smoke_asset_tetrahedral_shell_cup_drop_3d passed")
    print(f"cup_center_drop {center_drop:.9e}")
    print(f"floor_violation {floor_violation:.9e}")


if __name__ == "__main__":
    main()
