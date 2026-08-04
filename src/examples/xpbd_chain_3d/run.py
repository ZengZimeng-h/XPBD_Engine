"""Run a minimal 3D XPBD chain example on CUDA."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from xpbd.core.runtime import init_taichi_cuda
from xpbd.render.ggui_particles import (
    GGUIParticleRenderer,
    ParticleRenderConfig,
)
if os.environ.get("XPBD_BACKEND", "").lower() == "warp":
    from warp_xpbd.constraints.distance import DistanceConstraints
    from warp_xpbd.core.config import SolverConfig
    from warp_xpbd.core.runtime import init_warp_cuda
    from warp_xpbd.core.solver import XPBDSolver
    from warp_xpbd.core.state import SimulationState
else:
    from examples.common.particle_setup import (
        setup_chain_distance_constraints,
        setup_chain_particles,
    )
    from xpbd.constraints.distance import DistanceConstraints
    from xpbd.core.config import SolverConfig
    from xpbd.core.solver import XPBDSolver
    from xpbd.core.state import SimulationState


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
    parser.add_argument("--show-window", action="store_true")
    parser.add_argument("--keep-open", action="store_true")
    parser.add_argument("--realtime", action="store_true")
    return parser.parse_args()


def chain_stats(state: SimulationState, spacing: float) -> dict[str, float]:
    count = state.count()
    positions = state.x.to_numpy()[:count]
    velocities = state.v.to_numpy()[:count]
    tip = positions[-1]
    root = positions[0]

    total_length = 0.0
    max_error = 0.0
    for i in range(count - 1):
        segment = positions[i + 1] - positions[i]
        length = float((segment * segment).sum() ** 0.5)
        total_length += length
        max_error = max(max_error, abs(length - spacing))

    return {
        "root_y": float(root[1]),
        "tip_y": float(tip[1]),
        "tip_speed": float((velocities[-1] * velocities[-1]).sum() ** 0.5),
        "total_length": total_length,
        "max_distance_error": max_error,
    }


def main() -> None:
    args = parse_args()
    init_taichi_cuda()

    if args.particles < 2:
        raise ValueError("--particles must be at least 2")
    if args.mass <= 0.0:
        raise ValueError("--mass must be positive")
    if args.spacing <= 0.0:
        raise ValueError("--spacing must be positive")
    if args.dt <= 0.0:
        raise ValueError("--dt must be positive")
    if args.steps < 0:
        raise ValueError("--steps must be non-negative")
    if args.iterations < 1:
        raise ValueError("--iterations must be at least 1")
    if args.substeps < 1:
        raise ValueError("--substeps must be at least 1")
    if args.compliance < 0.0:
        raise ValueError("--compliance must be non-negative")

    warp_backend = os.environ.get("XPBD_BACKEND", "").lower() == "warp"
    if warp_backend:
        state = SimulationState(args.particles, init_warp_cuda())
    else:
        state = SimulationState(max_particles=args.particles)
    constraints = DistanceConstraints(max_constraints=args.particles - 1, state=state)
    config = SolverConfig(
        dt=args.dt,
        substeps=args.substeps,
        iterations=args.iterations,
        gravity_y=args.gravity_y,
    )
    solver = XPBDSolver(state=state, distance_constraints=constraints, config=config)

    if warp_backend:
        positions = np.zeros((args.particles, 3), dtype=np.float32)
        positions[:, 0] = (
            -0.5 * args.spacing * (args.particles - 1)
            + args.spacing * np.arange(args.particles, dtype=np.float32)
        )
        positions[:, 1] = 0.5
        inv_masses = np.full(args.particles, 1.0 / args.mass, dtype=np.float32)
        inv_masses[0] = 0.0
        state.upload_particles(positions, inv_masses)
        particle_i = np.arange(args.particles - 1, dtype=np.int32)
        constraints.upload(
            particle_i,
            particle_i + 1,
            np.full(args.particles - 1, args.spacing, dtype=np.float32),
            np.full(args.particles - 1, args.compliance, dtype=np.float32),
        )
    else:
        setup_chain_particles(
            state,
            args.particles,
            (-0.5 * args.spacing * (args.particles - 1), 0.5, 0.0),
            args.spacing,
            args.mass,
        )
        setup_chain_distance_constraints(
            constraints,
            args.particles,
            args.spacing,
            args.compliance,
        )

    if args.show_window:
        renderer = GGUIParticleRenderer(
            ParticleRenderConfig(
                title="XPBD Chain 3D",
                camera_position=(0.0, 0.5, 2.2),
                camera_lookat=(0.0, 0.1, 0.0),
                particle_radius=max(0.012, 0.22 * args.spacing),
            ),
            show_window=True,
        )
        try:
            renderer.run_window_loop(
                steps=args.steps,
                dt=args.dt,
                step=solver.step,
                draw=lambda: renderer.render_particles(state.x, state.count()),
                realtime=args.realtime,
                keep_open=args.keep_open,
            )
        finally:
            renderer.destroy()
    else:
        for _ in range(args.steps):
            solver.step()

    stats = chain_stats(state, args.spacing)
    print("example xpbd_chain_3d")
    print("backend cuda")
    print(f"particles {state.count()}")
    print(f"constraints {constraints.count()}")
    print(f"steps {args.steps}")
    print(f"dt {args.dt}")
    print(f"iterations {args.iterations}")
    print(f"substeps {args.substeps}")
    print(f"compliance {args.compliance}")
    print(f"root_y {stats['root_y']:.6f}")
    print(f"tip_y {stats['tip_y']:.6f}")
    print(f"tip_speed {stats['tip_speed']:.6f}")
    print(f"total_length {stats['total_length']:.6f}")
    print(f"max_distance_error {stats['max_distance_error']:.6e}")


if __name__ == "__main__":
    main()
