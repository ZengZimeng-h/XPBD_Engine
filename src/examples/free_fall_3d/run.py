"""Compare CUDA particle integration against free-fall analytic results."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from xpbd.core.integrator import ParticleIntegrator
from xpbd.core.runtime import init_taichi_cuda
from xpbd.core.state import SimulationState
from examples.common.particle_setup import setup_lattice_particles


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--dt", type=float, default=1.0 / 120.0)
    parser.add_argument("--substeps", type=int, default=1)
    parser.add_argument("--initial-y", type=float, default=1.0)
    parser.add_argument("--gravity-y", type=float, default=-9.81)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.steps < 0:
        raise ValueError("--steps must be non-negative")
    if args.dt <= 0.0:
        raise ValueError("--dt must be positive")
    if args.substeps < 1:
        raise ValueError("--substeps must be at least 1")


def main() -> None:
    args = parse_args()
    validate_args(args)
    init_taichi_cuda()

    state = SimulationState(max_particles=1)
    setup_lattice_particles(
        state,
        (1, 1, 1),
        (0.0, args.initial_y, 0.0),
        1.0,
        1.0,
    )
    integrator = ParticleIntegrator(state)

    sub_dt = args.dt / args.substeps
    total_substeps = args.steps * args.substeps
    for _ in range(total_substeps):
        integrator.predict_positions(sub_dt, args.gravity_y)
        integrator.update_velocities(sub_dt)

    positions = state.x.to_numpy()
    velocities = state.v.to_numpy()
    sim_y = float(positions[0, 1])
    sim_vy = float(velocities[0, 1])

    total_time = args.steps * args.dt
    continuous_y = args.initial_y + 0.5 * args.gravity_y * total_time * total_time
    continuous_vy = args.gravity_y * total_time

    discrete_y = (
        args.initial_y
        + args.gravity_y * sub_dt * sub_dt * total_substeps * (total_substeps + 1) * 0.5
    )
    discrete_vy = args.gravity_y * sub_dt * total_substeps

    print("example free_fall_3d")
    print("backend cuda")
    print(f"steps {args.steps}")
    print(f"substeps {args.substeps}")
    print(f"dt {args.dt}")
    print(f"total_time {total_time:.6f}")
    print(f"sim_y {sim_y:.9f}")
    print(f"continuous_y {continuous_y:.9f}")
    print(f"discrete_y {discrete_y:.9f}")
    print(f"continuous_error_y {abs(sim_y - continuous_y):.9e}")
    print(f"discrete_error_y {abs(sim_y - discrete_y):.9e}")
    print(f"sim_vy {sim_vy:.9f}")
    print(f"continuous_vy {continuous_vy:.9f}")
    print(f"discrete_vy {discrete_vy:.9f}")
    print(f"continuous_error_vy {abs(sim_vy - continuous_vy):.9e}")
    print(f"discrete_error_vy {abs(sim_vy - discrete_vy):.9e}")


if __name__ == "__main__":
    main()
