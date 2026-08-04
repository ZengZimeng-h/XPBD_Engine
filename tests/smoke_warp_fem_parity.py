"""One-iteration Taichi/Warp parity for triangle and tetra block XPBD."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from xpbd.constraints.tetra_strain import (
    TetrahedralStrainConstraints as TaichiTetra,
)
from xpbd.constraints.triangle_strain import (
    TriangleStrainConstraints as TaichiTriangle,
)
from xpbd.core.runtime import init_taichi_cuda
from xpbd.core.state import SimulationState as TaichiState


def taichi_triangle() -> np.ndarray:
    positions = np.array([[0, 0, 0], [1.1, 0, 0], [0, 1, 0]], np.float32)
    state = TaichiState(3)
    state.particle_count[None] = 3
    state.x.from_numpy(positions)
    state.x_prev.from_numpy(positions)
    state.v.from_numpy(np.zeros_like(positions))
    state.inv_mass.from_numpy(np.ones(3, np.float32))
    constraints = TaichiTriangle(1, state)
    constraints.triangle_count[None] = 1
    constraints.particle_a.from_numpy(np.array([0], np.int32))
    constraints.particle_b.from_numpy(np.array([1], np.int32))
    constraints.particle_c.from_numpy(np.array([2], np.int32))
    constraints.color.from_numpy(np.array([0], np.int32))
    constraints.area.from_numpy(np.array([0.5], np.float32))
    constraints.rest_grad.from_numpy(
        np.array([[[-1, -1], [1, 0], [0, 1]]], np.float32)
    )
    constraints.compliance.from_numpy(
        np.array([np.eye(3) * 1.0e-5], np.float32)
    )
    constraints.damping_beta.from_numpy(np.zeros(1, np.float32))
    constraints.lambda_accum.from_numpy(np.zeros((1, 3), np.float32))
    constraints.solve(0.01)
    return state.x.to_numpy()


def taichi_tetra() -> np.ndarray:
    positions = np.array(
        [[0, 0, 0], [1.1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32
    )
    state = TaichiState(4)
    state.particle_count[None] = 4
    state.x.from_numpy(positions)
    state.x_prev.from_numpy(positions)
    state.v.from_numpy(np.zeros_like(positions))
    state.inv_mass.from_numpy(np.ones(4, np.float32))
    constraints = TaichiTetra(1, state)
    constraints.tetrahedron_count[None] = 1
    for field, value in (
        (constraints.particle_a, 0),
        (constraints.particle_b, 1),
        (constraints.particle_c, 2),
        (constraints.particle_d, 3),
    ):
        field.from_numpy(np.array([value], np.int32))
    constraints.color.from_numpy(np.array([0], np.int32))
    constraints.volume.from_numpy(np.array([1.0 / 6.0], np.float32))
    constraints.rest_grad.from_numpy(
        np.array([[[-1, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1]]], np.float32)
    )
    constraints.compliance.from_numpy(
        np.array([np.eye(6) * 1.0e-5], np.float32)
    )
    constraints.damping_beta.from_numpy(np.zeros(1, np.float32))
    constraints.lambda_accum.from_numpy(np.zeros((1, 6), np.float32))
    constraints.solve(0.01)
    return state.x.to_numpy()


def warp_results() -> tuple[np.ndarray, np.ndarray]:
    from warp_xpbd.constraints.tetra_strain import TetrahedralStrainConstraints
    from warp_xpbd.constraints.triangle_strain import TriangleStrainConstraints
    from warp_xpbd.core.runtime import init_warp_cuda
    from warp_xpbd.core.state import SimulationState

    device = init_warp_cuda()
    triangle_positions = np.array(
        [[0, 0, 0], [1.1, 0, 0], [0, 1, 0]], np.float32
    )
    triangle_state = SimulationState(3, device)
    triangle_state.upload_particles(triangle_positions, np.ones(3, np.float32))
    triangle = TriangleStrainConstraints(1, triangle_state)
    triangle.upload(
        np.array([0]), np.array([1]), np.array([2]), np.array([0.5]),
        np.array([[[-1, -1], [1, 0], [0, 1]]]),
        np.array([np.eye(3) * 1.0e-5]),
    )
    triangle.solve(0.01)

    tetra_positions = np.array(
        [[0, 0, 0], [1.1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32
    )
    tetra_state = SimulationState(4, device)
    tetra_state.upload_particles(tetra_positions, np.ones(4, np.float32))
    tetra = TetrahedralStrainConstraints(1, tetra_state)
    tetra.upload(
        np.array([0]), np.array([1]), np.array([2]), np.array([3]),
        np.array([1.0 / 6.0]),
        np.array([[[-1, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1]]]),
        np.array([np.eye(6) * 1.0e-5]),
    )
    tetra.solve(0.01)
    return triangle_state.positions_numpy(), tetra_state.positions_numpy()


def main() -> None:
    init_taichi_cuda()
    ti_triangle = taichi_triangle()
    ti_tetra = taichi_tetra()
    wp_triangle, wp_tetra = warp_results()
    triangle_error = float(np.max(np.abs(ti_triangle - wp_triangle)))
    tetra_error = float(np.max(np.abs(ti_tetra - wp_tetra)))
    assert triangle_error < 2.0e-6
    assert tetra_error < 2.0e-6
    print("smoke_warp_fem_parity passed")
    print(f"triangle_max_error {triangle_error:.6e}")
    print(f"tetra_max_error {tetra_error:.6e}")


if __name__ == "__main__":
    main()
