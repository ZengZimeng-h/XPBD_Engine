"""Smoke test for mixed fluid/non-fluid Scene particles."""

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
            grid_shape=(8, 8, 8),
            max_particles_per_cell=16,
            max_neighbors_per_particle=64,
        )
    )
    solid = scene.add_particle_lattice(
        shape=(1, 1, 1),
        origin=(0.43, 0.45, 0.43),
        spacing=0.08,
        particle_mass=1.0,
        phase=7,
        name="non_fluid_particle",
    )
    fluid = scene.add_fluid_block(
        shape=(3, 3, 3),
        origin=(0.35, 0.45, 0.35),
        spacing=0.08,
        particle_mass=1.0,
        particle_radius=0.035,
        kernel_radius=0.16,
        density_compliance=1.0e-8,
        phase=1,
        name="fluid_particles",
    )
    scene.add_static_box_collider(
        min_corner=(0.0, 0.0, 0.0),
        max_corner=(1.0, 1.0, 1.0),
        particle_radius=0.035,
        compliance=0.0,
    )
    scene.build()

    require(solid.range is not None, "solid handle missing range")
    require(fluid.range is not None, "fluid handle missing range")
    require(solid.range.start == 0, "solid should be the first particle range")
    require(solid.range.count == 1, "unexpected solid particle count")
    require(fluid.range.start == 1, "fluid range should follow solid range")
    require(fluid.range.count == 27, "unexpected fluid particle count")
    require(scene.particle_count() == 28, "unexpected mixed scene particle count")

    for _ in range(5):
        scene.step()

    stats = scene.density_error_stats()
    density = scene.simulation.density.density.to_numpy()
    require(float(density[solid.range.start]) == 0.0, "non-fluid density must stay zero")
    require(np.all(density[fluid.range.start : fluid.range.stop] > 0.0), "fluid density must be positive")
    require(math.isfinite(stats["avg_density_error"]), "density stats are not finite")
    require(scene.contact_stats()["contact_overflows"] == 0, "contact buffer overflowed")

    print("smoke_mixed_phase_scene passed")
    print(f"particles {scene.particle_count()}")
    print(f"solid_density {float(density[solid.range.start]):.6f}")
    print(f"avg_density_error {stats['avg_density_error']:.6e}")


if __name__ == "__main__":
    main()
