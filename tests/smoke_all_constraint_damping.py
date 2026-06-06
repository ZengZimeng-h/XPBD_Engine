"""Smoke test for XPBD damping on non-density constraints."""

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
from xpbd.scene import DistanceConstraintSpec, Scene, SceneConfig


def run_distance_scene(damping_beta: float) -> np.ndarray:
    scene = Scene(SceneConfig(solver=SolverConfig(dt=1.0 / 60.0, iterations=6, gravity_y=0.0)))
    scene.add_particle_lattice(
        shape=(2, 1, 1),
        origin=(0.40, 0.50, 0.50),
        spacing=0.16,
        particle_mass=1.0,
        name="chain",
    )
    scene.add_distance_constraints(
        DistanceConstraintSpec(
            particle_i=[0],
            particle_j=[1],
            rest_lengths=[0.28],
            compliances=[1.0e-4],
            damping_betas=[damping_beta],
        )
    )
    scene.build()
    for _ in range(5):
        scene.step()
    assert scene.state is not None
    return scene.state.x.to_numpy()[: scene.particle_count()]


def run_static_contact_scene(damping_beta: float) -> np.ndarray:
    scene = Scene(SceneConfig(solver=SolverConfig(dt=1.0 / 60.0, iterations=6, gravity_y=0.0)))
    scene.add_particle_lattice(
        shape=(1, 1, 1),
        origin=(0.50, 0.02, 0.50),
        spacing=1.0,
        particle_mass=1.0,
        name="contact_particle",
    )
    scene.add_static_box_collider(
        min_corner=(0.0, 0.0, 0.0),
        max_corner=(1.0, 1.0, 1.0),
        particle_radius=0.05,
        compliance=1.0e-4,
        damping_beta=damping_beta,
    )
    scene.build()
    for _ in range(5):
        scene.step()
    assert scene.state is not None
    return scene.state.x.to_numpy()[: scene.particle_count()]


def run_pair_contact_scene(damping_beta: float) -> np.ndarray:
    scene = Scene(
        SceneConfig(
            solver=SolverConfig(dt=1.0 / 60.0, iterations=6, gravity_y=0.0),
            grid_shape=(8, 8, 8),
            max_particles_per_cell=8,
            max_neighbors_per_particle=16,
            max_particle_pair_contacts=16,
        )
    )
    scene.add_particle_lattice(
        shape=(1, 1, 1),
        origin=(0.48, 0.50, 0.50),
        spacing=1.0,
        particle_mass=1.0,
        phase=1,
        name="a",
    )
    scene.add_particle_lattice(
        shape=(1, 1, 1),
        origin=(0.54, 0.50, 0.50),
        spacing=1.0,
        particle_mass=1.0,
        phase=2,
        name="b",
    )
    scene.add_particle_pair_contact(
        phase_a=1,
        phase_b=2,
        radius_a=0.05,
        radius_b=0.05,
        compliance=1.0e-4,
        damping_beta=damping_beta,
    )
    scene.build()
    assert scene.state is not None
    velocities = scene.state.v.to_numpy()
    velocities[0] = (1.2, 0.0, 0.0)
    velocities[1] = (-1.2, 0.0, 0.0)
    scene.state.v.from_numpy(velocities.astype(np.float32))
    for _ in range(5):
        scene.step()
    return scene.state.x.to_numpy()[: scene.particle_count()]


def require_different(name: str, undamped: np.ndarray, damped: np.ndarray) -> None:
    delta = float(np.linalg.norm(damped - undamped))
    if not math.isfinite(delta):
        raise AssertionError(f"{name} damping delta is not finite")
    if delta <= 1.0e-7:
        raise AssertionError(f"{name} damping beta did not affect trajectory")
    if not np.all(np.isfinite(damped)):
        raise AssertionError(f"{name} damping produced non-finite positions")


def main() -> None:
    init_taichi_cuda()

    beta = 5000.0
    require_different("distance", run_distance_scene(0.0), run_distance_scene(beta))
    require_different(
        "static_contact",
        run_static_contact_scene(0.0),
        run_static_contact_scene(beta),
    )
    require_different(
        "pair_contact",
        run_pair_contact_scene(0.0),
        run_pair_contact_scene(beta),
    )

    print("smoke_all_constraint_damping passed")


if __name__ == "__main__":
    main()
