"""Smoke test for the cantilever beam Newton reference comparison."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = PROJECT_ROOT / "src" / "examples" / "cantilever_beam_2d" / "run.py"


def run_example() -> dict[str, str]:
    command = [
        sys.executable,
        str(EXAMPLE),
        "--segments-x",
        "4",
        "--segments-y",
        "1",
        "--steps",
        "40",
        "--iterations",
        "40",
        "--substeps",
        "2",
        "--damping-beta",
        "0.2",
        "--compare-newton",
        "--newton-max-iterations",
        "80",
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

    require(values.get("backend") == "cuda", "cantilever comparison did not use CUDA")
    require(values.get("compare_newton") == "True", "Newton comparison was not enabled")
    require(values.get("newton_success") == "True", values.get("newton_message", ""))
    require(int(values["particles"]) == 10, "unexpected particle count")
    require(int(values["triangles"]) == 8, "unexpected triangle count")

    tip = float(values["tip_deflection"])
    fixed = float(values["fixed_edge_max_displacement"])
    newton_tip = float(values["newton_tip_deflection"])
    newton_error = float(values["newton_relative_tip_error"])
    newton_gradient = float(values["newton_gradient_norm"])
    newton_fixed = float(values["newton_fixed_edge_max_displacement"])

    for name, value in (
        ("tip", tip),
        ("fixed", fixed),
        ("newton_tip", newton_tip),
        ("newton_error", newton_error),
        ("newton_gradient", newton_gradient),
        ("newton_fixed", newton_fixed),
    ):
        require(math.isfinite(value), f"{name} is not finite")

    require(tip > 0.0, "XPBD beam should sag downward")
    require(newton_tip > 0.0, "Newton reference beam should sag downward")
    require(fixed < 1.0e-6, "XPBD fixed edge moved")
    require(newton_fixed < 1.0e-12, "Newton fixed edge moved")
    require(newton_gradient < 1.0e-2, "Newton reference did not converge tightly enough")
    require(newton_error < 0.30, "XPBD should roughly match Newton reference")

    print("smoke_cantilever_newton_reference passed")
    print(f"tip {tip:.9e}")
    print(f"newton_tip {newton_tip:.9e}")
    print(f"newton_relative_tip_error {newton_error:.9e}")


if __name__ == "__main__":
    main()
