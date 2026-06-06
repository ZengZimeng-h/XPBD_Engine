"""Smoke test mesh-to-particle sampling for the bundled cup asset."""

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from xpbd.geometry.mesh_sampling import sample_mesh_particles
from xpbd.scene import AssetTransform


def main() -> None:
    samples = sample_mesh_particles(
        PROJECT_ROOT / "src" / "examples" / "assets" / "cup.glb",
        sampling_mode="surface",
        spacing=0.05,
        transform=AssetTransform(
            translation=(0.2, 0.3, 0.4),
            rotation_euler=(0.1, 0.2, 0.3),
            scale=0.12,
        ),
    )

    if samples.count <= 0:
        raise AssertionError("asset sampling produced no particles")
    if not np.all(np.isfinite(samples.local_positions)):
        raise AssertionError("local asset samples contain non-finite values")
    if not np.all(np.isfinite(samples.world_positions)):
        raise AssertionError("world asset samples contain non-finite values")
    if samples.local_positions.shape != samples.world_positions.shape:
        raise AssertionError("local/world sample shapes do not match")

    print("asset_samples", samples.count)
    print("asset_bounds_min", samples.world_positions.min(axis=0))
    print("asset_bounds_max", samples.world_positions.max(axis=0))


if __name__ == "__main__":
    main()
