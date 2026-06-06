"""Dense/small-particle smoke test for fluid coupled to an elastic box."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = PROJECT_ROOT / "src" / "examples" / "fluid_elastic_box_3d" / "run.py"


def run_example() -> dict[str, str]:
    command = [
        sys.executable,
        str(EXAMPLE),
        "--steps",
        "80",
        "--iterations",
        "10",
        "--substeps",
        "2",
        "--fluid-nx",
        "6",
        "--fluid-ny",
        "6",
        "--fluid-nz",
        "6",
        "--fluid-spacing",
        "0.045",
        "--fluid-radius",
        "0.025",
        "--fluid-mass",
        "0.216",
        "--kernel-radius",
        "0.10",
        "--box-spacing",
        "0.05",
        "--solid-radius",
        "0.035",
        "--solid-mass",
        "0.432",
        "--max-particles-per-cell",
        "128",
        "--max-neighbors",
        "384",
        "--max-pair-contacts",
        "131072",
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

    fluid_particles = int(values["fluid_particles"])
    elastic_particles = int(values["elastic_particles"])
    distance_constraints = int(values["distance_constraints"])
    fluid_in_box_particles = int(values["fluid_in_box_particles"])
    pair_contacts = int(values["max_pair_contacts_seen"])
    pair_violation = float(values["max_pair_contact_violation"])

    require(values.get("backend") == "cuda", "example did not use CUDA")
    require(fluid_particles == 216, "dense fluid particle count changed")
    require(elastic_particles == 441, "dense elastic shell particle count changed")
    require(distance_constraints > 2000, "dense elastic shell created too few constraints")
    require(pair_contacts > 0, "dense fluid-solid contacts were never generated")
    require(fluid_in_box_particles >= fluid_particles // 2, "too few fluid particles entered the box")
    require(int(values["pair_contact_overflows"]) == 0, "pair contact buffer overflowed")
    require(int(values["cell_overflows"]) == 0, "spatial hash cell buffer overflowed")
    require(int(values["neighbor_overflows"]) == 0, "spatial hash neighbor buffer overflowed")
    require(math.isfinite(pair_violation), "pair contact violation is not finite")
    require(pair_violation < 5.0e-3, "dense contact violation is too large")

    for key in (
        "rest_density",
        "avg_density_error",
        "max_density_error",
        "fluid_min_y",
        "fluid_max_y",
        "elastic_mobile_max_displacement",
    ):
        require(math.isfinite(float(values[key])), f"{key} is not finite")

    print("smoke_dense_fluid_elastic_box passed")
    print(f"fluid_particles {fluid_particles}")
    print(f"elastic_particles {elastic_particles}")
    print(f"distance_constraints {distance_constraints}")
    print(f"fluid_in_box_particles {fluid_in_box_particles}")
    print(f"max_pair_contacts_seen {pair_contacts}")
    print(f"max_pair_contact_violation {pair_violation:.9e}")


if __name__ == "__main__":
    main()
