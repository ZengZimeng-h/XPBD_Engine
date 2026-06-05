"""Compare XPBD compliant distance constraint with Hooke static extension."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from xpbd.constraints.distance import DistanceConstraints
from xpbd.core.config import SolverConfig
from xpbd.core.runtime import init_taichi_cuda
from xpbd.core.solver import XPBDSolver
from xpbd.core.state import SimulationState
from examples.common.particle_setup import (
    setup_chain_distance_constraints,
    setup_segment_particles,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--dt", type=float, default=1.0 / 120.0)
    parser.add_argument("--substeps", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--mass", type=float, default=1.0)
    parser.add_argument("--rest-length", type=float, default=0.3)
    parser.add_argument("--compliance", type=float, default=1.0e-3)
    parser.add_argument("--gravity-y", type=float, default=-9.81)
    parser.add_argument("--anchor-y", type=float, default=1.0)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.steps < 0:
        raise ValueError("--steps must be non-negative")
    if args.dt <= 0.0:
        raise ValueError("--dt must be positive")
    if args.substeps < 1:
        raise ValueError("--substeps must be at least 1")
    if args.iterations < 1:
        raise ValueError("--iterations must be at least 1")
    if args.mass <= 0.0:
        raise ValueError("--mass must be positive")
    if args.rest_length <= 0.0:
        raise ValueError("--rest-length must be positive")
    if args.compliance < 0.0:
        raise ValueError("--compliance must be non-negative")


def main() -> None:
    args = parse_args()
    validate_args(args)
    init_taichi_cuda()

    state = SimulationState(max_particles=2)
    setup_segment_particles(
        state,
        (0.0, args.anchor_y, 0.0),
        (0.0, args.anchor_y - args.rest_length, 0.0),
        args.mass,
        fix_first=True,
    )

    constraints = DistanceConstraints(max_constraints=1, state=state)
    setup_chain_distance_constraints(
        constraints,
        2,
        args.rest_length,
        args.compliance,
    )
    solver = XPBDSolver(
        state=state,
        distance_constraints=constraints,
        config=SolverConfig(
            dt=args.dt,
            substeps=args.substeps,
            iterations=args.iterations,
            gravity_y=args.gravity_y,
        ),
    )

    for _ in range(args.steps):
        solver.step()

    positions = state.x.to_numpy()[:2]
    velocities = state.v.to_numpy()[:2]
    segment = positions[0] - positions[1]
    length = float((segment * segment).sum() ** 0.5)
    extension = length - args.rest_length
    analytic_extension = args.compliance * args.mass * abs(args.gravity_y)
    extension_error = abs(extension - analytic_extension)

    print("example elastic_static_3d")
    print("backend cuda")
    print(f"steps {args.steps}")
    print(f"dt {args.dt}")
    print(f"iterations {args.iterations}")
    print(f"substeps {args.substeps}")
    print(f"mass {args.mass}")
    print(f"rest_length {args.rest_length}")
    print(f"compliance {args.compliance}")
    print(f"sim_length {length:.9f}")
    print(f"sim_extension {extension:.9f}")
    print(f"analytic_extension {analytic_extension:.9f}")
    print(f"extension_error {extension_error:.9e}")
    print(f"free_y {float(positions[1, 1]):.9f}")
    print(f"free_vy {float(velocities[1, 1]):.9f}")


if __name__ == "__main__":
    main()
