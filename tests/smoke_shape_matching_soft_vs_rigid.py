"""Smoke test shape-matching stiffness differentiates rigid and soft assets."""

import sys
import tempfile
from pathlib import Path

import numpy as np
import trimesh

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from xpbd.core.config import SolverConfig
from xpbd.core.runtime import init_taichi_cuda
from xpbd.scene import AssetTransform, Scene, SceneConfig


def pairwise_shape_error(positions: np.ndarray, rest_positions: np.ndarray) -> float:
    current = positions[:, None, :] - positions[None, :, :]
    rest = rest_positions[:, None, :] - rest_positions[None, :, :]
    return float(
        np.abs(
            np.sqrt((current * current).sum(axis=2))
            - np.sqrt((rest * rest).sum(axis=2))
        ).mean()
    )


def distort_range(positions: np.ndarray, start: int, stop: int) -> None:
    body_positions = positions[start:stop]
    center = body_positions.mean(axis=0)
    positions[start:stop, 0] = center[0] + 1.50 * (body_positions[:, 0] - center[0])
    positions[start:stop, 2] = center[2] + 0.70 * (body_positions[:, 2] - center[2])


def main() -> None:
    init_taichi_cuda()
    with tempfile.TemporaryDirectory() as temp_dir:
        asset_path = Path(temp_dir) / "box.obj"
        trimesh.creation.box(extents=(0.30, 0.24, 0.20)).export(asset_path)

        scene = Scene(
            SceneConfig(
                solver=SolverConfig(dt=1.0 / 60.0, substeps=1, iterations=1, gravity_y=0.0),
            )
        )
        rigid = scene.add_rigid_asset(
            path=str(asset_path),
            sampling_mode="surface",
            spacing=0.08,
            particle_mass=0.05,
            particle_radius=0.025,
            motion="dynamic",
            transform=AssetTransform(translation=(-0.3, 0.0, 0.0)),
            shape_matching_stiffness=1.0,
            name="rigid_asset",
        )
        soft = scene.add_deformable_asset(
            path=str(asset_path),
            sampling_mode="surface",
            spacing=0.08,
            particle_mass=0.05,
            particle_radius=0.025,
            motion="dynamic",
            transform=AssetTransform(translation=(0.3, 0.0, 0.0)),
            shape_matching_stiffness=0.35,
            name="soft_asset",
        )
        scene.build()

        if (
            scene.state is None
            or scene.simulation is None
            or rigid.range is None
            or soft.range is None
            or scene.simulation.shape_matching_constraints is None
        ):
            raise RuntimeError("soft-vs-rigid asset scene did not build")

        rest = scene.state.x.to_numpy()[: scene.particle_count()]
        perturbed = rest.copy()
        distort_range(perturbed, rigid.range.start, rigid.range.stop)
        distort_range(perturbed, soft.range.start, soft.range.stop)
        scene.state.x.from_numpy(perturbed.astype(np.float32))

        scene.simulation.shape_matching_constraints.solve()
        after = scene.state.x.to_numpy()[: scene.particle_count()]
        rigid_error = pairwise_shape_error(
            after[rigid.range.start : rigid.range.stop],
            rest[rigid.range.start : rigid.range.stop],
        )
        soft_error = pairwise_shape_error(
            after[soft.range.start : soft.range.stop],
            rest[soft.range.start : soft.range.stop],
        )

    if not rigid_error < soft_error * 0.6:
        raise AssertionError(
            f"rigid asset should restore shape more strongly than soft asset: {rigid_error} vs {soft_error}"
        )

    print(f"rigid_error_after {rigid_error:.6e}")
    print(f"soft_error_after {soft_error:.6e}")
    print(f"shape_matching_groups {scene.shape_matching_constraint_count()}")


if __name__ == "__main__":
    main()
