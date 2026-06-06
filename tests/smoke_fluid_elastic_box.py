"""Smoke test for fluid particles coupled to a procedural elastic box."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = PROJECT_ROOT / "src" / "examples" / "fluid_elastic_box_3d" / "run.py"


def run_example(*extra_args: str) -> dict[str, str]:
    command = [sys.executable, str(EXAMPLE), "--steps", "40", *extra_args]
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


def validate_common(values: dict[str, str]) -> None:
    require(values.get("backend") == "cuda", "example did not use CUDA")
    require(int(values["fluid_particles"]) == 64, "unexpected fluid count")
    require(int(values["elastic_particles"]) > 0, "elastic box did not create particles")
    require(int(values["distance_constraints"]) > 0, "elastic box did not create constraints")
    require(int(values["max_pair_contacts_seen"]) > 0, "fluid-solid contacts were never generated")
    require(int(values["pair_contact_overflows"]) == 0, "pair contact buffer overflowed")
    require(int(values["cell_overflows"]) == 0, "spatial hash cell buffer overflowed")
    require(int(values["neighbor_overflows"]) == 0, "spatial hash neighbor buffer overflowed")
    require(int(values["fluid_in_box_particles"]) > 0, "no fluid particles entered the elastic box region")

    for key in (
        "avg_density_error",
        "fluid_min_y",
        "fluid_max_y",
        "elastic_mobile_max_displacement",
        "max_pair_contact_violation",
    ):
        require(math.isfinite(float(values[key])), f"{key} is not finite")


def main() -> None:
    stiff = run_example()
    soft = run_example("--stretch-compliance", "1e-5", "--bend-compliance", "1e-4")
    validate_common(stiff)
    validate_common(soft)

    stiff_displacement = float(stiff["elastic_mobile_max_displacement"])
    soft_displacement = float(soft["elastic_mobile_max_displacement"])
    require(stiff_displacement > 0.0, "stiff elastic box did not move at all")
    require(soft_displacement > stiff_displacement * 1.3, "soft box should deform more")

    print("smoke_fluid_elastic_box passed")
    print(f"stiff_displacement {stiff_displacement:.9e}")
    print(f"soft_displacement {soft_displacement:.9e}")
    print(f"stiff_pair_contacts {stiff['max_pair_contacts_seen']}")
    print(f"soft_pair_contacts {soft['max_pair_contacts_seen']}")


if __name__ == "__main__":
    main()
