"""Smoke test for GPU particle rendering through Taichi GGUI."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = PROJECT_ROOT / "src" / "examples" / "particle_viewer_3d" / "run.py"
OUTPUT = PROJECT_ROOT / "outputs" / "test_renders" / "smoke_particle_viewer.png"


def main() -> None:
    if OUTPUT.exists():
        OUTPUT.unlink()

    completed = subprocess.run(
        [
            sys.executable,
            str(EXAMPLE),
            "--save-image",
            str(OUTPUT),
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

    if values.get("backend") != "cuda":
        raise AssertionError("particle viewer did not use CUDA")
    if int(values["particles"]) != 32:
        raise AssertionError("unexpected rendered particle count")
    if not OUTPUT.exists():
        raise AssertionError("viewer did not write an image")
    if OUTPUT.stat().st_size <= 0:
        raise AssertionError("rendered image is empty")

    print("smoke_particle_viewer passed")
    print(f"image {OUTPUT}")
    print(f"bytes {OUTPUT.stat().st_size}")


if __name__ == "__main__":
    main()

