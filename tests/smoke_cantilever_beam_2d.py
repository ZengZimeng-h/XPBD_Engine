"""Smoke test for the XPBD triangular FEM cantilever beam example."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = PROJECT_ROOT / "src" / "examples" / "cantilever_beam_2d" / "run.py"


def run_example(youngs_modulus: str) -> dict[str, str]:
    command = [
        sys.executable,
        str(EXAMPLE),
        "--youngs-modulus",
        youngs_modulus,
        "--steps",
        "120",
        "--iterations",
        "60",
        "--substeps",
        "2",
        "--damping-beta",
        "0.2",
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
    require(int(hard["particles"]) == 125, "unexpected hard beam particle count")
    require(int(soft["particles"]) == 125, "unexpected soft beam particle count")
    require(int(hard["triangles"]) == 192, "unexpected hard beam triangle count")
    require(int(soft["triangles"]) == 192, "unexpected soft beam triangle count")

    hard_tip = float(hard["tip_deflection"])
    soft_tip = float(soft["tip_deflection"])
    hard_analytic = float(hard["analytic_tip_deflection"])
    soft_analytic = float(soft["analytic_tip_deflection"])
    hard_error = float(hard["relative_tip_error"])
    soft_error = float(soft["relative_tip_error"])
    hard_fixed = float(hard["fixed_edge_max_displacement"])
    soft_fixed = float(soft["fixed_edge_max_displacement"])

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
    require(hard_fixed < 1.0e-6, "hard beam fixed edge moved")
    require(soft_fixed < 1.0e-6, "soft beam fixed edge moved")
    require(hard_error < 0.6, "hard beam should roughly match analytic deflection")
    require(soft_error < 0.6, "soft beam should roughly match analytic deflection")

    print("smoke_cantilever_beam_2d passed")
    print(f"hard_tip {hard_tip:.9e}")
    print(f"hard_analytic {hard_analytic:.9e}")
    print(f"soft_tip {soft_tip:.9e}")
    print(f"soft_analytic {soft_analytic:.9e}")


if __name__ == "__main__":
    main()
