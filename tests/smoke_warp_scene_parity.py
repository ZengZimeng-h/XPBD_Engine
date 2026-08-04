"""Whole-scene Taichi/Warp position parity for each constraint family."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from xpbd.core.config import SolverConfig
from xpbd.core.runtime import init_taichi_cuda
from xpbd.scene import Scene as TaichiScene
from xpbd.scene import SceneConfig
from warp_xpbd.scene import Scene as WarpScene


def config() -> SceneConfig:
    return SceneConfig(
        solver=SolverConfig(dt=1.0 / 120.0, substeps=1, iterations=4),
        grid_shape=(8, 8, 8),
        max_particles_per_cell=32,
        max_neighbors_per_particle=64,
    )


def run(scene_type, setup, steps: int) -> np.ndarray:
    scene = scene_type(config())
    setup(scene)
    scene.build()
    for _ in range(steps):
        scene.step()
    return scene.state.x.to_numpy()[: scene.particle_count()]


def compare(name: str, setup, steps: int, tolerance: float) -> None:
    taichi = run(TaichiScene, setup, steps)
    warp = run(WarpScene, setup, steps)
    error = float(np.max(np.abs(taichi - warp)))
    assert error < tolerance, f"{name} max error {error:.6e}"
    print(f"{name}_max_error {error:.6e}")


def main() -> None:
    init_taichi_cuda()
    compare(
        "free_fall",
        lambda scene: scene.add_particle_lattice(
            shape=(2, 1, 1),
            origin=(0.0, 0.5, 0.0),
            spacing=0.1,
            particle_mass=1.0,
        ),
        20,
        2.0e-6,
    )
    compare(
        "distance",
        lambda scene: scene.add_elastic_box(
            min_corner=(0.0, 0.5, 0.0),
            max_corner=(0.2, 0.7, 0.2),
            spacing=0.2,
            particle_mass=1.0,
            stretch_compliance=1.0e-6,
            bend_compliance=1.0e-5,
            fix_bottom=False,
        ),
        10,
        2.0e-5,
    )
    compare(
        "triangle",
        lambda scene: scene.add_cantilever_beam(
            origin=(0.0, 0.5, 0.0),
            length=0.4,
            height=0.1,
            segments_x=2,
            segments_y=1,
            thickness=0.05,
            density=1000.0,
            youngs_modulus=1.0e6,
            poisson_ratio=0.3,
            fix_left=True,
        ),
        5,
        2.0e-5,
    )
    compare(
        "tetra",
        lambda scene: scene.add_tetrahedral_cantilever_beam(
            origin=(0.0, 0.5, 0.0),
            length=0.2,
            height=0.1,
            depth=0.1,
            segments_x=1,
            segments_y=1,
            segments_z=1,
            density=1000.0,
            youngs_modulus=1.0e6,
            poisson_ratio=0.3,
            fix_left=True,
        ),
        5,
        2.0e-5,
    )
    def setup_fluid(scene) -> None:
        scene.add_fluid_block(
            shape=(3, 3, 3),
            origin=(0.35, 0.45, 0.35),
            spacing=0.08,
            particle_mass=1.0,
            particle_radius=0.035,
            kernel_radius=0.16,
            density_compliance=1.0e-8,
            density_damping_beta=5000.0,
        )
        scene.add_static_box_collider(
            min_corner=(0.0, 0.0, 0.0),
            max_corner=(1.0, 1.0, 1.0),
            particle_radius=0.035,
            compliance=0.0,
        )

    compare("fluid_contact", setup_fluid, 10, 2.0e-4)
    print("smoke_warp_scene_parity passed")


if __name__ == "__main__":
    main()
