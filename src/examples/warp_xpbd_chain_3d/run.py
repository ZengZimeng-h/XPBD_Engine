"""Run the minimal 3D XPBD chain with NVIDIA Warp on CUDA."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from warp_xpbd import (
    DistanceConstraints,
    SimulationState,
    SolverConfig,
    XPBDSolver,
    init_warp_cuda,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--particles", type=int, default=16)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--dt", type=float, default=1.0 / 120.0)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--substeps", type=int, default=1)
    parser.add_argument("--spacing", type=float, default=0.08)
    parser.add_argument("--mass", type=float, default=1.0)
    parser.add_argument("--compliance", type=float, default=1.0e-6)
    parser.add_argument("--gravity-y", type=float, default=-9.81)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.particles < 2:
        raise ValueError("--particles must be at least 2")
    if args.mass <= 0.0 or args.spacing <= 0.0:
        raise ValueError("--mass and --spacing must be positive")
    if args.steps < 0 or args.compliance < 0.0:
        raise ValueError("--steps and --compliance must be non-negative")

    device = init_warp_cuda()
    state = SimulationState(args.particles, device)
    constraints = DistanceConstraints(args.particles - 1, state)
    config = SolverConfig(
        dt=args.dt,
        substeps=args.substeps,
        iterations=args.iterations,
        gravity_y=args.gravity_y,
    )

    positions = np.zeros((args.particles, 3), dtype=np.float32)
    positions[:, 0] = (
        -0.5 * args.spacing * (args.particles - 1)
        + args.spacing * np.arange(args.particles, dtype=np.float32)
    )
    positions[:, 1] = 0.5
    inv_masses = np.full(args.particles, 1.0 / args.mass, dtype=np.float32)
    inv_masses[0] = 0.0
    state.upload_particles(positions, inv_masses)

    count = args.particles - 1
    particle_i = np.arange(count, dtype=np.int32)
    constraints.upload(
        particle_i,
        particle_i + 1,
        np.full(count, args.spacing, dtype=np.float32),
        np.full(count, args.compliance, dtype=np.float32),
    )

    solver = XPBDSolver(state, constraints, config)
    for _ in range(args.steps):
        solver.step()
    solver.synchronize()

    final_positions = state.positions_numpy()
    final_velocities = state.velocities_numpy()
    segments = final_positions[1:] - final_positions[:-1]
    lengths = np.linalg.norm(segments, axis=1)
    errors = np.abs(lengths - args.spacing)

    print("example warp_xpbd_chain_3d")
    print(f"backend {device.alias}")
    print(f"particles {state.count()}")
    print(f"constraints {constraints.count()}")
    print(f"steps {args.steps}")
    print(f"root_y {final_positions[0, 1]:.6f}")
    print(f"tip_y {final_positions[-1, 1]:.6f}")
    print(f"tip_speed {np.linalg.norm(final_velocities[-1]):.6f}")
    print(f"total_length {lengths.sum():.6f}")
    print(f"max_distance_error {errors.max():.6e}")


if __name__ == "__main__":
    main()
