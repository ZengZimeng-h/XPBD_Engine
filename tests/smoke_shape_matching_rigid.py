"""Smoke test UPP shape matching restores a distorted rigid asset."""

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
    current_lengths = np.sqrt((current * current).sum(axis=2))
    rest_lengths = np.sqrt((rest * rest).sum(axis=2))
    return float(np.abs(current_lengths - rest_lengths).mean())


def distort(positions: np.ndarray) -> np.ndarray:
    center = positions.mean(axis=0)
    result = positions.copy()
    result[:, 0] = center[0] + 1.45 * (result[:, 0] - center[0])
    result[:, 1] = center[1] + 0.75 * (result[:, 1] - center[1])
    return result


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
        body = scene.add_rigid_asset(
            path=str(asset_path),
            sampling_mode="surface",
            spacing=0.08,
            particle_mass=0.05,
            particle_radius=0.025,
            motion="dynamic",
            transform=AssetTransform(),
            shape_matching_stiffness=1.0,
            name="rigid_box_asset",
        )
        scene.build()

        if scene.state is None or scene.simulation is None or body.range is None:
            raise RuntimeError("rigid asset scene did not build")
        constraints = scene.simulation.shape_matching_constraints
        if constraints is None or constraints.count() != 1:
            raise AssertionError("rigid asset did not create one shape-matching group")

        rest = scene.state.x.to_numpy()[: scene.particle_count()]
        perturbed = distort(rest)
        scene.state.x.from_numpy(perturbed.astype(np.float32))

        before = pairwise_shape_error(
            perturbed[body.range.start : body.range.stop],
            rest[body.range.start : body.range.stop],
        )
        constraints.solve()
        after_positions = scene.state.x.to_numpy()[: scene.particle_count()]
        after = pairwise_shape_error(
            after_positions[body.range.start : body.range.stop],
            rest[body.range.start : body.range.stop],
        )
        body_ids = scene.state.body_id.to_numpy()[body.range.start : body.range.stop]

    if not np.all(body_ids == body_ids[0]):
        raise AssertionError("rigid asset particles do not share one body_id")
    if body_ids[0] < 0:
        raise AssertionError("rigid asset body_id was not assigned")
    if not after < before * 0.35:
        raise AssertionError(f"shape matching did not reduce rigid error enough: {before} -> {after}")

    print(f"rigid_shape_error_before {before:.6e}")
    print(f"rigid_shape_error_after {after:.6e}")
    print(f"rigid_asset_particles {body.range.count}")


if __name__ == "__main__":
    main()
