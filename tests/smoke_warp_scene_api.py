"""Run the existing Scene contract with the Warp backend."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from xpbd.core.config import SolverConfig
from xpbd.scene.specs import SceneConfig
from warp_xpbd.scene import Scene


def main() -> None:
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
    assert fluid.range is not None and fluid.range.count == 27
    assert scene.particle_count() == 27
    for _ in range(10):
        scene.step()
    positions = scene.state.x.to_numpy()[: scene.particle_count()]
    assert np.isfinite(positions).all()
    assert float(positions[:, 1].min()) >= 0.034
    assert scene.simulation.fluid_params.rest_density > 0.0
    assert scene.simulation.max_contact_overflows == 0
    print("smoke_warp_scene_api passed")
    print(f"particles {scene.particle_count()}")


if __name__ == "__main__":
    main()
