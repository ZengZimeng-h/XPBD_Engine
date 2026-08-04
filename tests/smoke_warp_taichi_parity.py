"""Compare the Warp and Taichi chain backends with identical inputs."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TAICHI_EXAMPLE = PROJECT_ROOT / "src" / "examples" / "xpbd_chain_3d" / "run.py"
WARP_EXAMPLE = (
    PROJECT_ROOT / "src" / "examples" / "warp_xpbd_chain_3d" / "run.py"
)


def run(example: Path) -> dict[str, str]:
    completed = subprocess.run(
        [
            sys.executable,
            str(example),
            "--steps",
            "120",
            "--iterations",
            "20",
            "--compliance",
            "1e-6",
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
    return values


def main() -> None:
    taichi = run(TAICHI_EXAMPLE)
    warp = run(WARP_EXAMPLE)
    assert taichi["backend"] == "cuda"
    assert warp["backend"].startswith("cuda:")
    for key, tolerance in (
        ("root_y", 1.0e-6),
        ("tip_y", 1.0e-4),
        ("tip_speed", 1.0e-4),
        ("total_length", 1.0e-5),
        ("max_distance_error", 1.0e-5),
    ):
        difference = abs(float(taichi[key]) - float(warp[key]))
        assert difference <= tolerance, (
            f"{key} differs by {difference:.6e}, tolerance {tolerance:.6e}"
        )
    print("smoke_warp_taichi_parity passed")


if __name__ == "__main__":
    main()
