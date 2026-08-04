"""Run an unchanged project example through the Warp compatibility launcher."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "run_warp.py"),
            str(
                PROJECT_ROOT
                / "src"
                / "examples"
                / "tetrahedral_cantilever_beam_3d"
                / "run.py"
            ),
            "--quality",
            "preview",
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
    assert values["beam_model"] == "tetrahedral_fem_strain_3d"
    assert int(values["particles"]) == 45
    assert int(values["tetrahedra"]) == 96
    assert float(values["fixed_face_max_displacement"]) < 1.0e-6
    assert 0.12 < float(values["tip_deflection"]) < 0.13
    print("smoke_warp_existing_example passed")


if __name__ == "__main__":
    main()
