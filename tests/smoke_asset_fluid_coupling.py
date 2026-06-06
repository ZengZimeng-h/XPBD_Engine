"""Smoke test sampled asset particles coupled to fluid density and contact."""

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from xpbd.core.config import SolverConfig
from xpbd.core.runtime import init_taichi_cuda
from xpbd.scene import AssetTransform, Scene, SceneConfig


FLUID_PHASE = 1
SOLID_PHASE = 2


def main() -> None:
    init_taichi_cuda()
    scene = Scene(
        SceneConfig(
            solver=SolverConfig(dt=1.0 / 120.0, substeps=1, iterations=3, gravity_y=-9.81),
            grid_shape=(16, 16, 16),
            max_particles_per_cell=64,
            max_neighbors_per_particle=256,
            max_particle_pair_contacts=16384,
            grid_origin=(0.0, 0.0, 0.0),
        )
    )
    cup = scene.add_rigid_asset(
        path=str(PROJECT_ROOT / "src" / "examples" / "assets" / "cup.glb"),
        sampling_mode="surface",
        spacing=0.06,
        particle_mass=0.04,
        particle_radius=0.014,
        phase=SOLID_PHASE,
        motion="fixed",
        transform=AssetTransform(translation=(0.30, 0.15, 0.30), scale=0.12),
        shape_matching_stiffness=1.0,
        name="fixed_sampled_cup",
    )
    fluid = scene.add_fluid_block(
        shape=(2, 3, 2),
        origin=(0.27, 0.25, 0.27),
        spacing=0.025,
        particle_mass=0.02,
        particle_radius=0.012,
        kernel_radius=0.05,
        density_compliance=1.0e-4,
        phase=FLUID_PHASE,
        name="small_fluid_block",
    )
    scene.add_fluid_density_support(
        phase=SOLID_PHASE,
        particle_mass=0.04,
        sampling_scale=1.0,
    )
    scene.add_particle_pair_contact(
        phase_a=FLUID_PHASE,
        phase_b=SOLID_PHASE,
        radius_a=0.012,
        radius_b=0.014,
        compliance=0.0,
    )
    scene.add_static_box_collider(
        min_corner=(0.0, 0.0, 0.0),
        max_corner=(0.8, 0.8, 0.8),
        particle_radius=0.012,
        compliance=0.0,
        name="bounds",
    )
    scene.build()

    if scene.state is None or cup.range is None or fluid.range is None:
        raise RuntimeError("asset-fluid scene did not build")

    positions = scene.state.x.to_numpy()[: scene.particle_count()]
    positions[fluid.range.start] = positions[cup.range.start] + np.asarray(
        [0.004, 0.0, 0.0],
        dtype=np.float32,
    )
    scene.state.x.from_numpy(positions.astype(np.float32))
    scene.state.x_prev.from_numpy(positions.astype(np.float32))

    for _ in range(2):
        scene.step()

    positions = scene.state.x.to_numpy()[: scene.particle_count()]
    spatial_stats = scene.spatial_hash_stats()
    pair_stats = scene.particle_pair_contact_stats()

    if not np.all(np.isfinite(positions)):
        raise AssertionError("asset-fluid positions contain non-finite values")
    if spatial_stats["cell_overflows"] != 0 or spatial_stats["neighbor_overflows"] != 0:
        raise AssertionError(f"asset-fluid spatial hash overflowed: {spatial_stats}")
    if pair_stats["pair_contact_overflows"] != 0:
        raise AssertionError(f"asset-fluid pair contact overflowed: {pair_stats}")
    if pair_stats["max_pair_contacts_seen"] <= 0:
        raise AssertionError("asset-fluid scene did not generate particle-pair contacts")

    print(f"asset_particles {cup.range.count}")
    print(f"fluid_particles {fluid.range.count}")
    print(f"pair_contacts_seen {pair_stats['max_pair_contacts_seen']}")
    print(f"cell_overflows {spatial_stats['cell_overflows']}")
    print(f"neighbor_overflows {spatial_stats['neighbor_overflows']}")


if __name__ == "__main__":
    main()
