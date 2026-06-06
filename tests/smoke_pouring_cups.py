"""Smoke test for the first 3D particle-shell pouring scene."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = PROJECT_ROOT / "src" / "examples" / "pouring_cups_3d" / "run.py"


def run_example(*extra_args: str) -> dict[str, str]:
    command = [
        sys.executable,
        str(EXAMPLE),
        "--steps",
        "240",
        "--substeps",
        "1",
        "--iterations",
        "6",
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
    source_count = int(values["source_particles"])
    target_count = int(values["target_particles"])
    fluid_count = int(values["fluid_particles"])
    source_region = int(values["source_region_fluid_particles"])
    target_region = int(values["target_region_fluid_particles"])
    outside_region = int(values["outside_region_fluid_particles"])

    require(values.get("backend") == "cuda", "example did not use CUDA")
    require(source_count == target_count, "containers should use matching particle shells")
    require(source_count > 0, "source container did not create particles")
    require(fluid_count == 64, "unexpected fluid particle count")
    require(int(values["distance_constraints"]) > 0, "containers did not create constraints")
    require(target_region > 0, "no fluid particles reached the target container region")
    require(
        source_region + target_region + outside_region == fluid_count,
        "region particle accounting should cover every fluid particle once",
    )
    require(int(values["max_pair_contacts_seen"]) > 0, "fluid-solid contacts were never generated")
    require(int(values["pair_contact_overflows"]) == 0, "pair contact buffer overflowed")
    require(int(values["cell_overflows"]) == 0, "spatial hash cell buffer overflowed")
    require(int(values["neighbor_overflows"]) == 0, "spatial hash neighbor buffer overflowed")

    for key in (
        "avg_density_error",
        "max_density_error",
        "fluid_min_y",
        "fluid_max_y",
        "fluid_total_particle_volume",
        "max_pair_contact_violation",
    ):
        require(math.isfinite(float(values[key])), f"{key} is not finite")

    print("smoke_pouring_cups passed")
    print(f"target_region_fluid_particles {target_region}")
    print(f"outside_region_fluid_particles {outside_region}")
    print(f"max_pair_contacts_seen {values['max_pair_contacts_seen']}")


if __name__ == "__main__":
    main()
