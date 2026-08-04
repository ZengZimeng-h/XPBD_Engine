"""Compile and validate Warp pair-contact and shape-matching kernels."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from warp_xpbd.collision.pair_contact import ParticlePairContactGenerator
from warp_xpbd.collision.spatial_hash import SpatialHash3D
from warp_xpbd.constraints.pair_contact import ParticlePairContactConstraints
from warp_xpbd.constraints.shape_matching import ShapeMatchingConstraints
from warp_xpbd.core.runtime import init_warp_cuda
from warp_xpbd.core.state import SimulationState


def main() -> None:
    device = init_warp_cuda()
    positions = np.array(
        [[0, 0, 0], [0.05, 0, 0], [0, 0.05, 0], [0, 0, 0.05]],
        dtype=np.float32,
    )
    state = SimulationState(4, device)
    state.upload_particles(
        positions,
        np.ones(4, dtype=np.float32),
        np.ones(4, dtype=np.int32),
    )
    grid = SpatialHash3D(state, (8, 8, 8))
    grid.build(0.0, 0.0, 0.0, 0.2)
    contacts = ParticlePairContactConstraints(32, state)
    generator = ParticlePairContactGenerator(state, grid, contacts)
    generator.generate(1, 1, 0.04, 0.04, 0.0, 0.0, 0)
    assert contacts.count() == 6
    contacts.solve(0.01)

    matching = ShapeMatchingConstraints(
        max_groups=1, max_particles_per_group=4, state=state
    )
    matching.upload(
        np.array([0], dtype=np.int32),
        np.array([4], dtype=np.int32),
        np.array([1.0], dtype=np.float32),
        positions - positions.mean(axis=0),
    )
    matching.solve()
    result = state.positions_numpy()
    distances = np.linalg.norm(result[:, None, :] - result[None, :, :], axis=2)
    reference = np.linalg.norm(
        positions[:, None, :] - positions[None, :, :], axis=2
    )
    assert np.max(np.abs(distances - reference)) < 1.0e-5
    print("smoke_warp_pair_shape passed")


if __name__ == "__main__":
    main()
