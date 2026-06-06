"""Smoke test for the lightweight XPBD-only Scene API."""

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


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def main() -> None:
    init_taichi_cuda()

    scene = Scene(
        SceneConfig(
            solver=SolverConfig(dt=1.0 / 120.0, substeps=1, iterations=2),
            grid_shape=(6, 6, 6),
            max_particles_per_cell=16,
            max_neighbors_per_particle=64,
        )
    )
    fluid = scene.add_fluid_block(
        shape=(3, 3, 3),
        origin=(0.35, 0.45, 0.35),
        spacing=0.08,
        particle_mass=1.0,
        particle_radius=0.035,
        kernel_radius=0.16,
        density_compliance=1.0e-8,
    )
    scene.add_static_box_collider(
        min_corner=(0.0, 0.0, 0.0),
        max_corner=(1.0, 1.0, 1.0),
        particle_radius=0.035,
        compliance=0.0,
    )
    scene.build()

    require(fluid.range is not None, "fluid handle did not receive a particle range")
    require(fluid.range.start == 0, "unexpected fluid range start")
    require(fluid.range.count == 27, "unexpected fluid range count")
    require(scene.particle_count() == 27, "unexpected scene particle count")

    for _ in range(10):
        scene.step()

    scene.compute_densities()
    positions = scene.state.x.to_numpy()[: scene.particle_count()]
    require(np.isfinite(positions).all(), "particle positions are not finite")
    require(float(positions[:, 1].min()) >= 0.034, "particles escaped below the box")

    simulation = scene.simulation
    require(simulation is not None, "scene did not build a simulation")
    require(simulation.fluid_params is not None, "scene did not build fluid params")
    require(math.isfinite(simulation.fluid_params.rest_density), "rest density is not finite")
    require(simulation.fluid_params.rest_density > 0.0, "rest density must be positive")
    require(simulation.max_contact_overflows == 0, "contact buffer overflowed")

    print("smoke_scene_api passed")
    print(f"particles {scene.particle_count()}")
    print(f"rest_density {simulation.fluid_params.rest_density:.6f}")
    print(f"max_contacts_seen {simulation.max_contacts_seen}")


if __name__ == "__main__":
    main()
