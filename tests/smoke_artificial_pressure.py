"""Smoke test for PBF artificial pressure in the fluid density solver."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from xpbd.core.config import SolverConfig
from xpbd.core.runtime import init_taichi_cuda
from xpbd.scene import Scene, SceneConfig


def build_scene(artificial_pressure_k: float) -> Scene:
    scene = Scene(
        SceneConfig(
            solver=SolverConfig(dt=1.0 / 120.0, substeps=1, iterations=4, gravity_y=0.0),
            grid_shape=(8, 8, 8),
            max_particles_per_cell=64,
            max_neighbors_per_particle=128,
        )
    )
    scene.add_fluid_block(
        shape=(4, 4, 4),
        origin=(0.32, 0.40, 0.32),
        spacing=0.065,
        particle_mass=1.0,
        particle_radius=0.03,
        kernel_radius=0.15,
        density_compliance=1.0e-4,
        rest_density=500.0,
        artificial_pressure_k=artificial_pressure_k,
        artificial_pressure_delta_q=0.1,
        name="compressed_fluid",
    )
    scene.add_static_box_collider(
        min_corner=(0.0, 0.0, 0.0),
        max_corner=(1.0, 1.0, 1.0),
        particle_radius=0.03,
        compliance=0.0,
    )
    scene.build()
    return scene


def run_scene(artificial_pressure_k: float) -> np.ndarray:
    scene = build_scene(artificial_pressure_k)
    for _ in range(6):
        scene.step()

    spatial_stats = scene.spatial_hash_stats()
    if spatial_stats["cell_overflows"] != 0:
        raise AssertionError("cell buffer overflowed")
    if spatial_stats["neighbor_overflows"] != 0:
        raise AssertionError("neighbor buffer overflowed")

    assert scene.state is not None
    positions = scene.state.x.to_numpy()[: scene.particle_count()]
    if not np.all(np.isfinite(positions)):
        raise AssertionError("non-finite particle positions")
    return positions


def main() -> None:
    init_taichi_cuda()

    baseline = run_scene(0.0)
    artificial_pressure = run_scene(1.0e-3)
    delta = float(np.linalg.norm(artificial_pressure - baseline))

    if not math.isfinite(delta):
        raise AssertionError("trajectory delta is not finite")
    if delta <= 1.0e-7:
        raise AssertionError("artificial pressure did not affect the trajectory")

    print("smoke_artificial_pressure passed")
    print(f"trajectory_delta {delta:.6e}")


if __name__ == "__main__":
    main()
