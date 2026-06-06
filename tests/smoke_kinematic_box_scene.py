"""Smoke test for kinematic box collider controllers."""

from __future__ import annotations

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


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def main() -> None:
    init_taichi_cuda()

    dt = 1.0 / 60.0
    steps = 30
    scene = Scene(SceneConfig(solver=SolverConfig(dt=dt, substeps=1, iterations=4, gravity_y=0.0)))
    particle = scene.add_particle_lattice(
        shape=(1, 1, 1),
        origin=(0.5, 0.1, 0.5),
        spacing=1.0,
        particle_mass=1.0,
        name="test_particle",
    )
    collider = scene.add_kinematic_box_collider(
        min_corner=(0.0, 0.0, 0.0),
        max_corner=(1.0, 1.0, 1.0),
        particle_radius=0.05,
        compliance=0.0,
        linear_velocity=(0.0, 0.5, 0.0),
        name="moving_box",
    )
    scene.build()

    initial_y = float(scene.state.x.to_numpy()[particle.range.start, 1])
    for _ in range(steps):
        scene.step()

    collider_state = scene.collider_state(collider)
    positions = scene.state.x.to_numpy()[: scene.particle_count()]
    final_y = float(positions[particle.range.start, 1])
    expected_translation = dt * steps * 0.5
    expected_min_y = expected_translation + 0.05

    require(np.isfinite(positions).all(), "particle positions are not finite")
    require(collider_state.transform.translation[1] > 0.24, "collider did not move up")
    require(abs(collider_state.transform.translation[1] - expected_translation) < 1.0e-5, "unexpected collider translation")
    require(final_y > initial_y + 0.19, "moving collider did not push the particle")
    require(final_y >= expected_min_y - 1.0e-5, "particle violated moving lower wall")
    require(scene.contact_stats()["max_contacts_seen"] > 0, "moving box generated no contacts")
    require(scene.contact_stats()["contact_overflows"] == 0, "contact buffer overflowed")

    print("smoke_kinematic_box_scene passed")
    print(f"initial_y {initial_y:.6f}")
    print(f"final_y {final_y:.6f}")
    print(f"box_translation_y {collider_state.transform.translation[1]:.6f}")


if __name__ == "__main__":
    main()
