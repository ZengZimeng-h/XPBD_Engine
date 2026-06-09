"""Smoke test for pouring a 2D square box into an elastic square box."""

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
    / "square_box_pour_elastic_box_2d"
    / "run.py"
)


def run_example() -> dict[str, str]:
    completed = subprocess.run(
        [sys.executable, str(EXAMPLE), "--steps", "180"],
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
        values.get("source_box_model") == "kinematic_triangular_fem_square_box_2d",
        "source box model changed",
    )
    require(
        values.get("receiving_box_model") == "dynamic_triangular_fem_square_box_2d",
        "receiving box model changed",
    )
    require(values.get("fluid_model") == "single_layer_xpbd_density", "fluid model changed")
    require(int(values["particles"]) == 641, "unexpected total particle count")
    require(int(values["pouring_box_particles"]) == 58, "unexpected pouring box particle count")
    require(int(values["receiving_box_particles"]) == 58, "unexpected receiving box particle count")
    require(int(values["fluid_particles"]) == 525, "unexpected fluid particle count")
    require(int(values["triangle_strain_constraints"]) == 112, "unexpected triangle strain count")
    require(int(values["tetrahedral_strain_constraints"]) == 0, "2D example should not use tetrahedra")
    require(int(values["shape_matching_constraints"]) == 0, "example should not use shape matching")
    require(int(values["max_pair_contacts_seen"]) > 0, "fluid-box contacts were not generated")
    require(int(values["pair_contact_overflows"]) == 0, "pair contact buffer overflowed")
    require(int(values["cell_overflows"]) == 0, "spatial hash cell buffer overflowed")
    require(int(values["neighbor_overflows"]) == 0, "spatial hash neighbor buffer overflowed")

    for key in (
        "pouring_box_angle_z",
        "source_stop_angle_degrees",
        "fluid_min_y",
        "fluid_max_y",
        "pouring_box_max_displacement",
        "receiving_box_fixed_max_displacement",
        "receiving_box_mobile_max_displacement",
        "max_pair_contact_violation",
        "rest_density",
    ):
        require(math.isfinite(float(values[key])), f"{key} is not finite")

    require(
        math.isclose(float(values["source_stop_angle_degrees"]), -30.0),
        "pouring box stop angle changed",
    )
    require(
        math.isclose(float(values["pouring_box_angle_z"]), -math.pi / 6.0, rel_tol=1.0e-6),
        "pouring box did not stop at -30 degrees",
    )
    require(int(values["fluid_in_receiving_box_particles"]) > 0, "no fluid reached receiving box")
    require(float(values["pouring_box_max_displacement"]) > 0.2, "pouring box did not move enough")
    require(float(values["receiving_box_fixed_max_displacement"]) < 1.0e-6, "receiving box anchor moved")
    require(
        float(values["receiving_box_mobile_max_displacement"]) > 1.0e-3,
        "receiving box did not deform",
    )
    require(float(values["fluid_min_y"]) > -0.20, "fluid escaped below safety bounds")

    print("smoke_square_box_pour_elastic_box_2d passed")
    print(f"fluid_in_receiving_box_particles {values['fluid_in_receiving_box_particles']}")
    print(f"receiving_box_mobile_max_displacement {values['receiving_box_mobile_max_displacement']}")


if __name__ == "__main__":
    main()
