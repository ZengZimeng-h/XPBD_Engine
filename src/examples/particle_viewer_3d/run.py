"""Render XPBD particles with Taichi GGUI."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from examples.common.particle_setup import (
    setup_chain_distance_constraints,
    setup_chain_particles,
)
from xpbd.constraints.distance import DistanceConstraints
from xpbd.core.config import SolverConfig
from xpbd.core.runtime import init_taichi_cuda
from xpbd.core.solver import XPBDSolver
from xpbd.core.state import SimulationState
from xpbd.render.ggui_particles import GGUIParticleRenderer, ParticleRenderConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--particles", type=int, default=32)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--dt", type=float, default=1.0 / 120.0)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--spacing", type=float, default=0.04)
    parser.add_argument("--mass", type=float, default=1.0)
    parser.add_argument("--compliance", type=float, default=1.0e-6)
    parser.add_argument("--particle-radius", type=float, default=0.018)
    parser.add_argument("--show-window", action="store_true")
    parser.add_argument("--keep-open", action="store_true")
    parser.add_argument("--realtime", action="store_true")
    parser.add_argument("--save-image", type=Path, default=None)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.particles < 2:
        raise ValueError("--particles must be at least 2")
    if args.steps < 0:
        raise ValueError("--steps must be non-negative")
    if args.duration is not None and args.duration < 0.0:
        raise ValueError("--duration must be non-negative")
    if args.dt <= 0.0:
        raise ValueError("--dt must be positive")
    if args.iterations < 1:
        raise ValueError("--iterations must be at least 1")
    if args.spacing <= 0.0:
        raise ValueError("--spacing must be positive")
    if args.mass <= 0.0:
        raise ValueError("--mass must be positive")
    if args.compliance < 0.0:
        raise ValueError("--compliance must be non-negative")
    if args.particle_radius <= 0.0:
        raise ValueError("--particle-radius must be positive")
    if not args.show_window and args.save_image is None:
        raise ValueError("use --show-window or provide --save-image")
    if args.keep_open and not args.show_window:
        raise ValueError("--keep-open requires --show-window")


def simulation_steps(args: argparse.Namespace) -> int:
    if args.duration is None:
        return args.steps
    return math.ceil(args.duration / args.dt)


def render_frame(
    renderer: GGUIParticleRenderer,
    state: SimulationState,
) -> None:
    renderer.draw_particles(state.x, particle_count=state.count())
    renderer.show()


def main() -> None:
    args = parse_args()
    validate_args(args)
    init_taichi_cuda()

    state = SimulationState(max_particles=args.particles)
    constraints = DistanceConstraints(max_constraints=args.particles - 1, state=state)
    setup_chain_particles(
        state,
        args.particles,
        (0.1, 0.75, 0.5),
        args.spacing,
        args.mass,
    )
    setup_chain_distance_constraints(
        constraints,
        args.particles,
        args.spacing,
        args.compliance,
    )
    solver = XPBDSolver(
        state=state,
        distance_constraints=constraints,
        config=SolverConfig(
            dt=args.dt,
            substeps=1,
            iterations=args.iterations,
            gravity_y=-9.81,
        ),
    )

    steps = simulation_steps(args)

    def reset_simulation() -> None:
        setup_chain_particles(
            state,
            args.particles,
            (0.1, 0.75, 0.5),
            args.spacing,
            args.mass,
        )
        setup_chain_distance_constraints(
            constraints,
            args.particles,
            args.spacing,
            args.compliance,
        )

    renderer = GGUIParticleRenderer(
        ParticleRenderConfig(
            title="XPBD GPU Particle Viewer",
            particle_radius=args.particle_radius,
            particle_color=(0.2, 0.58, 1.0),
        ),
        show_window=args.show_window,
    )
    try:
        if args.show_window:
            renderer.run_window_loop(
                steps=steps,
                dt=args.dt,
                step=solver.step,
                draw=lambda: render_frame(renderer, state),
                reset=reset_simulation,
                realtime=args.realtime,
                keep_open=args.keep_open,
            )
            if args.save_image is not None:
                renderer.draw_particles(state.x, particle_count=state.count())
                renderer.save_image(args.save_image)
        else:
            for _ in range(steps):
                solver.step()
            renderer.render_particles(
                state.x,
                particle_count=state.count(),
                save_image=args.save_image,
            )
    finally:
        renderer.destroy()

    print("example particle_viewer_3d")
    print("backend cuda")
    print(f"particles {state.count()}")
    print(f"simulated_steps {steps}")
    print(f"simulated_seconds {steps * args.dt:.6f}")
    if args.save_image is not None:
        print(f"save_image {args.save_image}")
    print(f"show_window {args.show_window}")
    print(f"keep_open {args.keep_open}")
    print(f"realtime {args.realtime}")


if __name__ == "__main__":
    main()
