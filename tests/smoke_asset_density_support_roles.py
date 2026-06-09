"""Smoke test asset density-support defaults."""

from pathlib import Path
import sys

import numpy as np
import taichi as ti

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from xpbd.scene import AssetTransform, Scene, SceneConfig


def main() -> None:
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)

    asset_path = PROJECT_ROOT / "src" / "examples" / "assets" / "cup.glb"
    scene = Scene(SceneConfig(grid_shape=(12, 12, 12), grid_origin=(-1.0, -1.0, -1.0)))
    rigid = scene.add_rigid_asset(
        path=str(asset_path),
        sampling_mode="solid",
        spacing=0.08,
        particle_mass=0.02,
        particle_radius=0.02,
        motion="dynamic",
        transform=AssetTransform(translation=(-0.3, 0.0, 0.0), scale=0.18),
    )
    soft = scene.add_deformable_asset(
        path=str(asset_path),
        sampling_mode="solid",
        spacing=0.08,
        particle_mass=0.02,
        particle_radius=0.02,
        motion="dynamic",
        transform=AssetTransform(translation=(0.3, 0.0, 0.0), scale=0.18),
    )
    scene.build()

    assert scene.state is not None
    density_support = scene.state.density_support_scale.to_numpy()
    rigid_range = scene.entity_range(rigid)
    soft_range = scene.entity_range(soft)

    rigid_values = density_support[rigid_range.start : rigid_range.stop]
    soft_values = density_support[soft_range.start : soft_range.stop]
    assert np.all(rigid_values == 0.0)
    assert np.all(soft_values == 1.0)

    print("smoke_asset_density_support_roles passed")
    print("rigid_particles", rigid_range.count)
    print("soft_particles", soft_range.count)


if __name__ == "__main__":
    main()
