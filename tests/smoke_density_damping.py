"""Smoke test for XPBD density constraint damping."""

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


def build_scene(damping_beta: float) -> Scene:
    scene = Scene(
        SceneConfig(
            solver=SolverConfig(dt=1.0 / 120.0, substeps=1, iterations=4),
            grid_shape=(8, 8, 8),
            max_particles_per_cell=32,
            max_neighbors_per_particle=96,
        )
    )
    scene.add_fluid_block(
        shape=(4, 4, 4),
        origin=(0.32, 0.45, 0.32),
        spacing=0.075,
        particle_mass=1.0,
        particle_radius=0.035,
        kernel_radius=0.15,
        density_compliance=1.0e-4,
        rest_density=500.0,
        density_damping_beta=damping_beta,
        name="fluid",
    )
    scene.add_static_box_collider(
        min_corner=(0.0, 0.0, 0.0),
        max_corner=(1.0, 1.0, 1.0),
        particle_radius=0.035,
        compliance=0.0,
    )
    scene.build()
    return scene


def run_scene(damping_beta: float) -> np.ndarray:
    scene = build_scene(damping_beta)
    positions = scene.state.x.to_numpy()[: scene.particle_count()]
    center = positions.mean(axis=0)
    velocities = scene.state.v.to_numpy()
    velocities[: scene.particle_count()] = (positions - center) * 4.0
    scene.state.v.from_numpy(velocities.astype(np.float32))

    for _ in range(8):
        scene.step()

    stats = scene.spatial_hash_stats()
    if stats["cell_overflows"] != 0:
        raise AssertionError("cell buffer overflowed")
    if stats["neighbor_overflows"] != 0:
        raise AssertionError("neighbor buffer overflowed")

    positions = scene.state.x.to_numpy()[: scene.particle_count()]
    if not np.all(np.isfinite(positions)):
        raise AssertionError("non-finite particle positions")
    return positions


def main() -> None:
    init_taichi_cuda()

    undamped = run_scene(0.0)
    damped = run_scene(5000.0)
    delta = float(np.linalg.norm(damped - undamped))

    if not math.isfinite(delta):
        raise AssertionError("position delta is not finite")
    if delta <= 1.0e-7:
        raise AssertionError("density damping beta did not affect the trajectory")

    print("smoke_density_damping passed")
    print(f"trajectory_delta {delta:.6e}")


if __name__ == "__main__":
    main()
