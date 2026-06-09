"""Smoke test for the 3D tetrahedral FEM cantilever beam example."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = PROJECT_ROOT / "src" / "examples" / "tetrahedral_cantilever_beam_3d" / "run.py"


def run_example(youngs_modulus: str) -> dict[str, str]:
    command = [
        sys.executable,
        str(EXAMPLE),
        "--quality",
        "interactive",
        "--youngs-modulus",
        youngs_modulus,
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
    hard = run_example("2e6")
    soft = run_example("1.5e6")

    require(hard.get("backend") == "cuda", "hard beam did not use CUDA")
    require(soft.get("backend") == "cuda", "soft beam did not use CUDA")
    require(
        hard.get("beam_model") == "tetrahedral_fem_strain_3d",
        "hard beam did not report tetrahedral FEM model",
    )
    require(
        soft.get("beam_model") == "tetrahedral_fem_strain_3d",
        "soft beam did not report tetrahedral FEM model",
    )
    require(int(hard["particles"]) == 63, "unexpected hard beam particle count")
    require(int(soft["particles"]) == 63, "unexpected soft beam particle count")
    require(int(hard["tetrahedra"]) == 144, "unexpected hard beam tetrahedron count")
    require(int(soft["tetrahedra"]) == 144, "unexpected soft beam tetrahedron count")
    require(
        int(hard["triangle_strain_constraints"]) == 0,
        "3D beam should not use triangles",
    )
    require(int(hard["distance_constraints"]) == 0, "3D beam should not use distances")
    require(
        int(hard["shape_matching_constraints"]) == 0,
        "3D beam should not use shape matching",
    )

    hard_tip = float(hard["tip_deflection"])
    soft_tip = float(soft["tip_deflection"])
    hard_analytic = float(hard["analytic_tip_deflection"])
    soft_analytic = float(soft["analytic_tip_deflection"])
    hard_error = float(hard["relative_tip_error"])
    soft_error = float(soft["relative_tip_error"])
    hard_fixed = float(hard["fixed_face_max_displacement"])
    soft_fixed = float(soft["fixed_face_max_displacement"])

    for name, value in (
        ("hard_tip", hard_tip),
        ("soft_tip", soft_tip),
        ("hard_analytic", hard_analytic),
        ("soft_analytic", soft_analytic),
        ("hard_error", hard_error),
        ("soft_error", soft_error),
        ("hard_fixed", hard_fixed),
        ("soft_fixed", soft_fixed),
    ):
        require(math.isfinite(value), f"{name} is not finite")

    require(hard_tip > 0.0, "hard beam should sag downward")
    require(soft_tip > hard_tip, "softer beam should sag more")
    require(soft_analytic > hard_analytic, "analytic soft beam should sag more")
    require(hard_fixed < 1.0e-6, "hard beam fixed face moved")
    require(soft_fixed < 1.0e-6, "soft beam fixed face moved")
    require(hard_error < 1.0, "hard beam should roughly match analytic deflection")
    require(soft_error < 1.0, "soft beam should roughly match analytic deflection")

    print("smoke_tetrahedral_cantilever_beam_3d passed")
    print(f"hard_tip {hard_tip:.9e}")
    print(f"hard_analytic {hard_analytic:.9e}")
    print(f"soft_tip {soft_tip:.9e}")
    print(f"soft_analytic {soft_analytic:.9e}")


if __name__ == "__main__":
    main()
