"""Smoke test for cup.glb modeled as a single-layer triangular shell."""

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
    / "asset_triangular_shell_cup_water_3d"
    / "run.py"
)


def run_example() -> dict[str, str]:
    completed = subprocess.run(
        [sys.executable, str(EXAMPLE), "--steps", "10"],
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
        values.get("cup_model") == "asset_single_layer_triangular_shell_cup_3d",
        "cup did not report single-layer triangular shell model",
    )
    require(
        values.get("constraint_model") == "triangle_fem_strain_3d_surface",
        "cup did not use surface triangle strain constraints",
    )
    require(
        values.get("bending_model") == "opposite_vertex_distance_hinges",
        "cup did not report hinge bending model",
    )
    require(
        values.get("scene_mode") == "pouring_triangular_shell_cups",
        "example did not report pouring triangular-shell scene mode",
    )
    require(int(values["particles"]) == 5760, "unexpected total particle count")
    require(int(values["cup_particles"]) == 3260, "unexpected cup particle count")
    require(int(values["pouring_cup_particles"]) == 1630, "unexpected pouring cup particle count")
    require(int(values["receiving_cup_particles"]) == 1630, "unexpected receiving cup particle count")
    require(int(values["cup_bottom_particles"]) == 690, "unexpected bottom particle count")
    require(int(values["pouring_cup_bottom_particles"]) == 345, "unexpected pouring bottom particle count")
    require(int(values["receiving_cup_bottom_particles"]) == 345, "unexpected receiving bottom particle count")
    require(int(values["fluid_particles"]) == 2500, "unexpected fluid particle count")
    require(
        int(values["triangle_strain_constraints"]) == 6124,
        "unexpected triangle strain count",
    )
    require(
        int(values["tetrahedral_strain_constraints"]) == 0,
        "single-layer shell should not use tetrahedra",
    )
    require(int(values["distance_constraints"]) == 7900, "unexpected hinge count")
    require(
        int(values["shape_matching_constraints"]) == 0,
        "single-layer shell should not use shape matching",
    )
    require(
        int(values["fluid_in_asset_bounds_particles"]) >= 2400,
        "too much water escaped the asset shell bounds",
    )
    require(int(values["max_pair_contacts_seen"]) > 0, "fluid-shell contacts were not generated")
    require(int(values["pair_contact_overflows"]) == 0, "pair contact buffer overflowed")
    require(int(values["cell_overflows"]) == 0, "spatial hash cell buffer overflowed")
    require(int(values["neighbor_overflows"]) == 0, "spatial hash neighbor buffer overflowed")

    for key in (
        "avg_density_error",
        "fluid_min_y",
        "fluid_max_y",
        "cup_fixed_max_displacement",
        "cup_mobile_max_displacement",
        "max_edge_length",
        "cup_max_edge_length",
        "cup_bottom_max_edge_length",
        "max_pair_contact_violation",
        "asset_scale",
        "pour_angle",
        "pour_angular_velocity",
        "pouring_cup_angle_z",
        "fluid_particle_mass",
        "fluid_total_mass",
        "solid_particle_mass",
        "kernel_radius",
        "density_damping_beta",
        "density_sor",
        "solid_density_scale",
        "artificial_pressure_k",
        "artificial_pressure_delta_q",
        "rest_density",
        "contact_compliance",
        "contact_damping_beta",
        "solid_opacity",
        "fluid_opacity",
        "receiving_cup_fixed_max_displacement",
        "receiving_cup_mobile_max_displacement",
        "pouring_cup_mobile_max_displacement",
    ):
        require(math.isfinite(float(values[key])), f"{key} is not finite")

    fixed = float(values["cup_fixed_max_displacement"])
    mobile = float(values["cup_mobile_max_displacement"])
    fluid_min_y = float(values["fluid_min_y"])
    fluid_max_y = float(values["fluid_max_y"])
    max_edge = float(values["max_edge_length"])
    cup_max_edge = float(values["cup_max_edge_length"])
    cup_bottom_max_edge = float(values["cup_bottom_max_edge_length"])
    pouring_mobile = float(values["pouring_cup_mobile_max_displacement"])
    receiving_fixed = float(values["receiving_cup_fixed_max_displacement"])
    receiving_mobile = float(values["receiving_cup_mobile_max_displacement"])
    require(math.isclose(float(values["asset_scale"]), 1.8e-1), "asset scale changed")
    require(math.isclose(float(values["pour_angle"]), 1.15), "pour angle changed")
    require(
        math.isclose(float(values["pour_angular_velocity"]), -1.0),
        "pour angular velocity changed",
    )
    require(
        math.isclose(float(values["pouring_cup_angle_z"]), -10.0 / 120.0, rel_tol=1.0e-5),
        "pouring cup did not rotate at the requested speed",
    )
    require(math.isclose(float(values["fluid_particle_mass"]), 1.0e-3), "fluid mass changed")
    require(math.isclose(float(values["solid_particle_mass"]), 1.0e-4), "solid mass changed")
    require(math.isclose(float(values["kernel_radius"]), 3.6e-2), "kernel radius changed")
    require(math.isclose(float(values["density_damping_beta"]), 5.0e3), "density damping changed")
    require(math.isclose(float(values["density_sor"]), 2.0e-1), "density SOR changed")
    require(math.isclose(float(values["solid_density_scale"]), 1.0), "solid density scale changed")
    require(math.isclose(float(values["artificial_pressure_k"]), 0.0), "artificial pressure k changed")
    require(
        math.isclose(float(values["artificial_pressure_delta_q"]), 1.0e-1),
        "artificial pressure delta q changed",
    )
    require(math.isclose(float(values["contact_compliance"]), 1.0e-6), "contact compliance changed")
    require(math.isclose(float(values["contact_damping_beta"]), 5.0e3), "contact damping changed")
    require(float(values["rest_density"]) > 0.0, "rest density was not initialized")
    require(values.get("render_backend") == "genesis", "default render backend changed")
    require(values.get("solid_render_mode") == "particle", "solid render mode changed")
    require(values.get("fluid_render_mode") == "recon", "fluid render mode changed")
    require(math.isclose(float(values["solid_opacity"]), 0.2), "solid opacity changed")
    require(math.isclose(float(values["fluid_opacity"]), 0.72), "fluid opacity changed")
    require(fixed < 1.0e-6, "fixed shell bottom moved")
    require(receiving_fixed < 1.0e-6, "receiving shell anchor moved")
    require(pouring_mobile > 0.0, "pouring cup did not move")
    require(receiving_mobile > 1.0e-3, "receiving shell did not deform")
    require(receiving_mobile < 5.0e-2, "receiving shell deformed too much in smoke run")
    require(mobile < 5.0e-2, "single-layer shell deformed too much")
    require(cup_max_edge <= max_edge * 1.001, "cup mesh exceeded max edge length")
    require(
        cup_bottom_max_edge <= max_edge * 1.001,
        "cup bottom mesh exceeded max edge length",
    )
    require(fluid_min_y >= 0.0, "fluid escaped below the safety bounds")
    require(fluid_max_y < 0.75, "fluid rose too far above the shell cup")

    print("smoke_asset_triangular_shell_cup_water_3d passed")
    print(f"cup_mobile_max_displacement {mobile:.9e}")
    print(f"receiving_cup_mobile_max_displacement {receiving_mobile:.9e}")
    print(f"fluid_min_y {fluid_min_y:.9e}")
    print(f"fluid_max_y {fluid_max_y:.9e}")


if __name__ == "__main__":
    main()
