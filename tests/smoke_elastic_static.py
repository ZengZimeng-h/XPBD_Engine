"""Smoke test comparing a compliant XPBD segment with Hooke equilibrium."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = PROJECT_ROOT / "src" / "examples" / "elastic_static_3d" / "run.py"


def run_example(compliance: str) -> dict[str, str]:
    command = [
        sys.executable,
        str(EXAMPLE),
        "--compliance",
        compliance,
        "--steps",
        "600",
        "--iterations",
        "4",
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
    stiff = run_example("1e-4")
    soft = run_example("1e-3")

    require(stiff.get("backend") == "cuda", "stiff run did not use CUDA")
    require(soft.get("backend") == "cuda", "soft run did not use CUDA")

    stiff_error = float(stiff["extension_error"])
    soft_error = float(soft["extension_error"])
    stiff_extension = float(stiff["sim_extension"])
    soft_extension = float(soft["sim_extension"])
    stiff_analytic = float(stiff["analytic_extension"])
    soft_analytic = float(soft["analytic_extension"])

    require(math.isfinite(stiff_error), "stiff extension error is not finite")
    require(math.isfinite(soft_error), "soft extension error is not finite")
    require(stiff_error < 5.0e-4, "stiff spring should match Hooke extension")
    require(soft_error < 5.0e-4, "soft spring should match Hooke extension")
    require(soft_extension > stiff_extension, "soft spring should stretch more")
    require(soft_analytic > stiff_analytic, "analytic soft spring should stretch more")

    print("smoke_elastic_static passed")
    print(f"stiff_extension {stiff_extension:.9f}")
    print(f"stiff_analytic {stiff_analytic:.9f}")
    print(f"soft_extension {soft_extension:.9f}")
    print(f"soft_analytic {soft_analytic:.9f}")


if __name__ == "__main__":
    main()

