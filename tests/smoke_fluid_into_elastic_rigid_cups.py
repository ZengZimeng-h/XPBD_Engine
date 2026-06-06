"""Smoke test for fluid falling into elastic and rigid high-resolution cups."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = PROJECT_ROOT / "src" / "examples" / "fluid_into_elastic_rigid_cups_3d" / "run.py"


def run_example(*extra_args: str) -> dict[str, str]:
    command = [
        sys.executable,
        str(EXAMPLE),
        "--steps",
        "20",
        "--substeps",
        "2",
        "--iterations",
        "10",
        *extra_args,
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
    elastic_cup_particles = int(values["elastic_cup_particles"])
    rigid_cup_particles = int(values["rigid_cup_particles"])
    elastic_fluid_particles = int(values["elastic_fluid_particles"])
    rigid_fluid_particles = int(values["rigid_fluid_particles"])

    require(values.get("backend") == "cuda", "example did not use CUDA")
    require(elastic_cup_particles == 2929, "unexpected elastic cup particle count")
    require(rigid_cup_particles == 2929, "unexpected rigid cup particle count")
    require(elastic_fluid_particles == 2048, "unexpected elastic-side fluid count")
    require(rigid_fluid_particles == 2048, "unexpected rigid-side fluid count")
    require(int(values["distance_constraints"]) > 30000, "cup constraints were not generated")
    require(int(values["elastic_fluid_in_cup_particles"]) > 0, "elastic-side fluid did not enter cup region")
    require(int(values["rigid_fluid_in_cup_particles"]) > 0, "rigid-side fluid did not enter cup region")
    require(float(values["rigid_cup_max_displacement"]) < 1.0e-7, "rigid cup moved")
    require(int(values["pair_contact_overflows"]) == 0, "pair contact buffer overflowed")
    require(int(values["cell_overflows"]) == 0, "spatial hash cell buffer overflowed")
    require(int(values["neighbor_overflows"]) == 0, "spatial hash neighbor buffer overflowed")

    for key in (
        "avg_density_error",
        "max_density_error",
        "elastic_cup_max_displacement",
        "rigid_cup_max_displacement",
        "elastic_fluid_total_particle_volume",
        "rigid_fluid_total_particle_volume",
    ):
        require(math.isfinite(float(values[key])), f"{key} is not finite")

    print("smoke_fluid_into_elastic_rigid_cups passed")
    print(f"elastic_fluid_in_cup_particles {values['elastic_fluid_in_cup_particles']}")
    print(f"rigid_fluid_in_cup_particles {values['rigid_fluid_in_cup_particles']}")
    print(f"elastic_cup_max_displacement {float(values['elastic_cup_max_displacement']):.9e}")


if __name__ == "__main__":
    main()
