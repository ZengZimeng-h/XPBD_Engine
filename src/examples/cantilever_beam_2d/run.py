"""Run the XPBD paper-style triangular FEM cantilever beam example."""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from xpbd.core.config import SolverConfig
from xpbd.core.runtime import init_taichi_cuda
from xpbd.render.ggui_particles import (
    GGUIParticleRenderer,
    ParticleRangeRenderBuffer,
    ParticleRenderConfig,
)
from xpbd.scene import ParticleRange, Scene, SceneConfig


BEAM_PHASE = 2


@dataclass
class BuiltCantileverBeamScene:
    scene: Scene
    beam_range: ParticleRange
    initial_positions: np.ndarray
    origin: tuple[float, float, float]
    length: float
    height: float
    thickness: float
    density: float
    youngs_modulus: float
    poisson_ratio: float
    gravity_y: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--dt", type=float, default=1.0 / 120.0)
    parser.add_argument("--substeps", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=60)
    parser.add_argument("--gravity-y", type=float, default=-9.81)
    parser.add_argument("--origin-x", type=float, default=0.0)
    parser.add_argument("--origin-y", type=float, default=0.0)
    parser.add_argument("--origin-z", type=float, default=0.0)
    parser.add_argument("--length", type=float, default=1.0)
    parser.add_argument("--height", type=float, default=0.2)
    parser.add_argument("--segments-x", type=int, default=24)
    parser.add_argument("--segments-y", type=int, default=4)
    parser.add_argument("--thickness", type=float, default=0.05)
    parser.add_argument("--density", type=float, default=500.0)
    parser.add_argument("--youngs-modulus", type=float, default=2.0e6)
    parser.add_argument("--poisson-ratio", type=float, default=0.3)
    parser.add_argument("--damping-beta", type=float, default=0.2)
    parser.add_argument("--compare-newton", action="store_true")
    parser.add_argument("--newton-max-iterations", type=int, default=80)
    parser.add_argument("--show-window", action="store_true")
    parser.add_argument("--keep-open", action="store_true")
    parser.add_argument("--realtime", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.steps < 0:
        raise ValueError("--steps must be non-negative")
    if args.duration is not None and args.duration < 0.0:
        raise ValueError("--duration must be non-negative")
    if args.dt <= 0.0:
        raise ValueError("--dt must be positive")
    if args.substeps < 1:
        raise ValueError("--substeps must be at least 1")
    if args.iterations < 1:
        raise ValueError("--iterations must be at least 1")
    if args.length <= 0.0:
        raise ValueError("--length must be positive")
    if args.height <= 0.0:
        raise ValueError("--height must be positive")
    if args.segments_x < 1:
        raise ValueError("--segments-x must be at least 1")
    if args.segments_y < 1:
        raise ValueError("--segments-y must be at least 1")
    if args.thickness <= 0.0:
        raise ValueError("--thickness must be positive")
    if args.density <= 0.0:
        raise ValueError("--density must be positive")
    if args.youngs_modulus <= 0.0:
        raise ValueError("--youngs-modulus must be positive")
    if args.poisson_ratio < 0.0 or args.poisson_ratio >= 0.49:
        raise ValueError("--poisson-ratio must be in [0, 0.49)")
    if args.damping_beta < 0.0:
        raise ValueError("--damping-beta must be non-negative")
    if args.newton_max_iterations < 1:
        raise ValueError("--newton-max-iterations must be at least 1")
    if args.keep_open and not args.show_window:
        raise ValueError("--keep-open requires --show-window")


def simulation_steps(args: argparse.Namespace) -> int:
    if args.duration is None:
        return args.steps
    return math.ceil(args.duration / args.dt)


def build_cantilever_scene(args: argparse.Namespace) -> BuiltCantileverBeamScene:
    origin = (args.origin_x, args.origin_y, args.origin_z)
    scene = Scene(
        SceneConfig(
            solver=SolverConfig(
                dt=args.dt,
                substeps=args.substeps,
                iterations=args.iterations,
                gravity_y=args.gravity_y,
            )
        )
    )
    beam = scene.add_cantilever_beam(
        origin=origin,
        length=args.length,
        height=args.height,
        segments_x=args.segments_x,
        segments_y=args.segments_y,
        thickness=args.thickness,
        density=args.density,
        youngs_modulus=args.youngs_modulus,
        poisson_ratio=args.poisson_ratio,
        damping_beta=args.damping_beta,
        phase=BEAM_PHASE,
        fix_left=True,
        name="triangular_fem_cantilever",
    )
    scene.build()

    if scene.state is None or beam.range is None:
        raise RuntimeError("cantilever scene did not build")

    initial_positions = scene.state.x.to_numpy()[: scene.particle_count()].copy()
    return BuiltCantileverBeamScene(
        scene=scene,
        beam_range=beam.range,
        initial_positions=initial_positions,
        origin=origin,
        length=args.length,
        height=args.height,
        thickness=args.thickness,
        density=args.density,
        youngs_modulus=args.youngs_modulus,
        poisson_ratio=args.poisson_ratio,
        gravity_y=args.gravity_y,
    )


def analytic_tip_deflection(built: BuiltCantileverBeamScene) -> float:
    q = built.density * built.height * built.thickness * abs(built.gravity_y)
    inertia = built.thickness * built.height**3 / 12.0
    return q * built.length**4 / (8.0 * built.youngs_modulus * inertia)


def beam_metrics(built: BuiltCantileverBeamScene) -> dict[str, float]:
    state = built.scene.state
    if state is None:
        raise RuntimeError("scene has no state")
    positions = state.x.to_numpy()[: state.count()]
    beam_positions = positions[built.beam_range.start : built.beam_range.stop]
    initial = built.initial_positions[built.beam_range.start : built.beam_range.stop]

    right_x = built.origin[0] + built.length
    left_x = built.origin[0]
    right_mask = np.isclose(initial[:, 0], right_x)
    left_mask = np.isclose(initial[:, 0], left_x)
    if not np.any(right_mask) or not np.any(left_mask):
        raise RuntimeError("cantilever end masks are empty")

    tip_deflection = float(np.mean(initial[right_mask, 1] - beam_positions[right_mask, 1]))
    fixed_displacement = beam_positions[left_mask] - initial[left_mask]
    fixed_edge_max_displacement = float(
        np.sqrt((fixed_displacement * fixed_displacement).sum(axis=1)).max()
    )
    analytic_tip = analytic_tip_deflection(built)
    relative_error = (
        abs(tip_deflection - analytic_tip) / analytic_tip
        if analytic_tip > 0.0
        else 0.0
    )
    return {
        "tip_deflection": tip_deflection,
        "analytic_tip_deflection": analytic_tip,
        "relative_tip_error": relative_error,
        "fixed_edge_max_displacement": fixed_edge_max_displacement,
    }


def newton_reference_metrics(
    built: BuiltCantileverBeamScene,
    args: argparse.Namespace,
) -> dict[str, float | int | bool | str]:
    from newton_reference import solve_static_cantilever_reference

    result = solve_static_cantilever_reference(
        origin=built.origin,
        length=built.length,
        height=built.height,
        segments_x=args.segments_x,
        segments_y=args.segments_y,
        thickness=built.thickness,
        density=built.density,
        youngs_modulus=built.youngs_modulus,
        poisson_ratio=built.poisson_ratio,
        gravity_y=built.gravity_y,
        max_iterations=args.newton_max_iterations,
    )
    xpbd = beam_metrics(built)["tip_deflection"]
    relative_tip_error = (
        abs(xpbd - result.tip_deflection) / abs(result.tip_deflection)
        if result.tip_deflection != 0.0
        else 0.0
    )
    return {
        "newton_success": result.success,
        "newton_iterations": result.iterations,
        "newton_energy": result.energy,
        "newton_gradient_norm": result.gradient_norm,
        "newton_tip_deflection": result.tip_deflection,
        "newton_relative_tip_error": relative_tip_error,
        "newton_fixed_edge_max_displacement": result.fixed_edge_max_displacement,
        "newton_message": result.message,
    }


def draw_scene(
    renderer: GGUIParticleRenderer,
    built: BuiltCantileverBeamScene,
    beam_buffer: ParticleRangeRenderBuffer,
) -> None:
    beam_buffer.copy_from(built.beam_range.start, built.beam_range.count)
    renderer.begin_frame()
    renderer.draw_particle_field(
        beam_buffer.centers,
        built.beam_range.count,
        radius=0.012,
        color=(0.95, 0.56, 0.12),
    )
    renderer.end_frame()
    renderer.show()


def run_windowed_simulation(
    renderer: GGUIParticleRenderer,
    args: argparse.Namespace,
    steps: int,
) -> BuiltCantileverBeamScene:
    built = build_cantilever_scene(args)
    beam_buffer = ParticleRangeRenderBuffer(built.beam_range.count, built.scene.state)

    def reset() -> None:
        nonlocal built, beam_buffer
        built = build_cantilever_scene(args)
        beam_buffer = ParticleRangeRenderBuffer(built.beam_range.count, built.scene.state)

    def step() -> None:
        built.scene.step()

    def draw() -> None:
        draw_scene(renderer, built, beam_buffer)

    renderer.run_window_loop(
        steps=steps,
        dt=args.dt,
        step=step,
        draw=draw,
        reset=reset,
        realtime=args.realtime,
        keep_open=args.keep_open,
    )
    return built


def main() -> None:
    args = parse_args()
    validate_args(args)
    init_taichi_cuda()

    steps = simulation_steps(args)
    if args.show_window:
        renderer = GGUIParticleRenderer(
            ParticleRenderConfig(
                title="XPBD Triangular FEM Cantilever Beam",
                camera_position=(0.5, 0.15, 1.8),
                camera_lookat=(0.5, 0.0, 0.0),
                particle_radius=0.012,
            ),
            show_window=True,
        )
        try:
            built = run_windowed_simulation(renderer, args, steps)
        finally:
            renderer.destroy()
    else:
        built = build_cantilever_scene(args)
        for _ in range(steps):
            built.scene.step()

    metrics = beam_metrics(built)
    newton_metrics = (
        newton_reference_metrics(built, args) if args.compare_newton else None
    )
    state = built.scene.state
    if state is None:
        raise RuntimeError("scene has no state")

    print("example cantilever_beam_2d")
    print("backend cuda")
    print(f"particles {state.count()}")
    print(f"triangles {built.scene.triangle_strain_constraint_count()}")
    print(f"steps {steps}")
    print(f"simulated_seconds {steps * args.dt:.6f}")
    print(f"iterations {args.iterations}")
    print(f"substeps {args.substeps}")
    print(f"youngs_modulus {args.youngs_modulus:.6e}")
    print(f"poisson_ratio {args.poisson_ratio:.6e}")
    print(f"damping_beta {args.damping_beta:.6e}")
    print(f"tip_deflection {metrics['tip_deflection']:.9e}")
    print(f"analytic_tip_deflection {metrics['analytic_tip_deflection']:.9e}")
    print(f"relative_tip_error {metrics['relative_tip_error']:.9e}")
    print(f"fixed_edge_max_displacement {metrics['fixed_edge_max_displacement']:.9e}")
    print(f"compare_newton {args.compare_newton}")
    if newton_metrics is not None:
        print(f"newton_success {newton_metrics['newton_success']}")
        print(f"newton_iterations {newton_metrics['newton_iterations']}")
        print(f"newton_energy {newton_metrics['newton_energy']:.9e}")
        print(f"newton_gradient_norm {newton_metrics['newton_gradient_norm']:.9e}")
        print(f"newton_tip_deflection {newton_metrics['newton_tip_deflection']:.9e}")
        print(
            "newton_relative_tip_error "
            f"{newton_metrics['newton_relative_tip_error']:.9e}"
        )
        print(
            "newton_fixed_edge_max_displacement "
            f"{newton_metrics['newton_fixed_edge_max_displacement']:.9e}"
        )
        print(f"newton_message {newton_metrics['newton_message']}")
    print(f"show_window {args.show_window}")
    print(f"keep_open {args.keep_open}")
    print(f"realtime {args.realtime}")


if __name__ == "__main__":
    main()
