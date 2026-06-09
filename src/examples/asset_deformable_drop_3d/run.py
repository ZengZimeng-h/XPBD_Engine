"""Drop a mesh-sampled deformable asset onto a static floor."""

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
from xpbd.render.genesis_style_particles import GenesisStyleParticleRenderer
from xpbd.scene import AssetTransform, ParticleRange, Scene, SceneConfig


SOLID_PHASE = 2


@dataclass
class BuiltDropScene:
    scene: Scene
    asset_range: ParticleRange
    initial_positions: np.ndarray
    shape_matching_stiffness: float


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--asset-path",
        type=Path,
        default=PROJECT_ROOT / "src" / "examples" / "assets" / "cup.glb",
    )
    parser.add_argument("--sampling-mode", choices=("surface", "solid"), default="surface")
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--dt", type=float, default=1.0 / 120.0)
    parser.add_argument("--substeps", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--gravity-y", type=float, default=-9.81)
    parser.add_argument("--asset-spacing", type=float, default=0.03)
    parser.add_argument("--asset-scale", type=float, default=0.22)
    parser.add_argument("--particle-radius", type=float, default=0.02)
    parser.add_argument("--particle-mass", type=float, default=0.03)
    parser.add_argument("--softness", type=float, default=0.35)
    parser.add_argument("--initial-height", type=float, default=0.85)
    parser.add_argument("--initial-x", type=float, default=0.5)
    parser.add_argument("--initial-z", type=float, default=0.5)
    parser.add_argument("--initial-vx", type=float, default=0.0)
    parser.add_argument("--initial-vy", type=float, default=0.0)
    parser.add_argument("--initial-vz", type=float, default=0.0)
    parser.add_argument("--initial-spin-x", type=float, default=0.0)
    parser.add_argument("--initial-spin-y", type=float, default=0.0)
    parser.add_argument("--initial-spin-z", type=float, default=0.0)
    parser.add_argument("--ground-y", type=float, default=0.0)
    parser.add_argument("--domain-size", type=float, default=1.0)
    parser.add_argument("--domain-height", type=float, default=1.4)
    parser.add_argument("--contact-compliance", type=float, default=0.0)
    parser.add_argument("--contact-damping-beta", type=float, default=0.0)
    parser.add_argument("--max-particles-per-cell", type=int, default=128)
    parser.add_argument("--max-neighbors", type=int, default=512)
    parser.add_argument("--show-window", action="store_true")
    parser.add_argument("--render-backend", choices=("genesis", "ggui"), default="genesis")
    parser.add_argument("--keep-open", action="store_true")
    parser.add_argument("--realtime", action="store_true")
    parser.add_argument("--opacity", type=float, default=0.75)
    return parser.parse_args(argv)


def validate_args(args: argparse.Namespace) -> None:
    if not args.asset_path.exists():
        raise ValueError(f"--asset-path does not exist: {args.asset_path}")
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
    for name in (
        "asset_spacing",
        "asset_scale",
        "particle_radius",
        "particle_mass",
        "domain_size",
        "domain_height",
    ):
        if getattr(args, name) <= 0.0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if not 0.0 <= args.softness <= 1.0:
        raise ValueError("--softness must be between 0 and 1")
    if not 0.0 <= args.opacity <= 1.0:
        raise ValueError("--opacity must be between 0 and 1")
    if args.contact_compliance < 0.0:
        raise ValueError("--contact-compliance must be non-negative")
    if args.contact_damping_beta < 0.0:
        raise ValueError("--contact-damping-beta must be non-negative")
    if args.max_particles_per_cell < 1:
        raise ValueError("--max-particles-per-cell must be positive")
    if args.max_neighbors < 1:
        raise ValueError("--max-neighbors must be positive")
    if args.keep_open and not args.show_window:
        raise ValueError("--keep-open requires --show-window")


def simulation_steps(args: argparse.Namespace) -> int:
    if args.duration is None:
        return args.steps
    return math.ceil(args.duration / args.dt)


def shape_matching_stiffness(args: argparse.Namespace) -> float:
    return 1.0 - args.softness


def build_scene(args: argparse.Namespace) -> BuiltDropScene:
    stiffness = shape_matching_stiffness(args)
    scene = Scene(
        SceneConfig(
            solver=SolverConfig(
                dt=args.dt,
                substeps=args.substeps,
                iterations=args.iterations,
                gravity_y=args.gravity_y,
            ),
            grid_shape=(48, 64, 48),
            max_particles_per_cell=args.max_particles_per_cell,
            max_neighbors_per_particle=args.max_neighbors,
            grid_origin=(0.0, args.ground_y - 0.05, 0.0),
        )
    )
    asset = scene.add_deformable_asset(
        path=str(args.asset_path),
        sampling_mode=args.sampling_mode,
        spacing=args.asset_spacing,
        particle_mass=args.particle_mass,
        particle_radius=args.particle_radius,
        phase=SOLID_PHASE,
        motion="dynamic",
        transform=AssetTransform(
            translation=(args.initial_x, args.initial_height, args.initial_z),
            scale=args.asset_scale,
            linear_velocity=(args.initial_vx, args.initial_vy, args.initial_vz),
            angular_velocity=(
                args.initial_spin_x,
                args.initial_spin_y,
                args.initial_spin_z,
            ),
        ),
        shape_matching_stiffness=stiffness,
        participates_in_fluid_density=False,
        frame_control="free",
        name="deformable_drop_asset",
    )
    scene.add_static_box_collider(
        min_corner=(0.0, args.ground_y, 0.0),
        max_corner=(args.domain_size, args.ground_y + args.domain_height, args.domain_size),
        particle_radius=args.particle_radius,
        compliance=args.contact_compliance,
        damping_beta=args.contact_damping_beta,
        name="floor_and_bounds",
    )
    scene.build()

    if scene.state is None or scene.simulation is None or asset.range is None:
        raise RuntimeError("asset drop scene did not build")

    positions = scene.state.x.to_numpy()[: scene.particle_count()]
    initial_positions = positions[asset.range.start : asset.range.stop].copy()
    return BuiltDropScene(
        scene=scene,
        asset_range=asset.range,
        initial_positions=initial_positions,
        shape_matching_stiffness=stiffness,
    )


def make_render_buffer(built: BuiltDropScene) -> ParticleRangeRenderBuffer:
    if built.scene.state is None:
        raise RuntimeError("scene has no state")
    return ParticleRangeRenderBuffer(built.asset_range.count, built.scene.state)


def draw_scene(
    renderer: GGUIParticleRenderer | GenesisStyleParticleRenderer,
    built: BuiltDropScene,
    asset_buffer: ParticleRangeRenderBuffer,
    args: argparse.Namespace,
) -> None:
    asset_buffer.copy_from(built.asset_range.start, built.asset_range.count)
    renderer.begin_frame()
    renderer.draw_particle_field(
        asset_buffer.centers,
        built.asset_range.count,
        radius=args.particle_radius,
        color=(0.86, 0.54, 0.22),
        opacity=args.opacity,
    )
    renderer.end_frame()
    renderer.show()


def run_windowed_simulation(
    renderer: GGUIParticleRenderer | GenesisStyleParticleRenderer,
    args: argparse.Namespace,
    steps: int,
) -> BuiltDropScene:
    built = build_scene(args)
    asset_buffer = make_render_buffer(built)

    def reset() -> None:
        nonlocal built, asset_buffer
        built = build_scene(args)
        asset_buffer = make_render_buffer(built)

    def step() -> None:
        built.scene.step()

    def draw() -> None:
        draw_scene(renderer, built, asset_buffer, args)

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


def run_headless_simulation(args: argparse.Namespace, steps: int) -> BuiltDropScene:
    built = build_scene(args)
    for _ in range(steps):
        built.scene.step()
    return built


def print_stats(built: BuiltDropScene, args: argparse.Namespace, steps: int) -> None:
    if built.scene.state is None:
        raise RuntimeError("scene has no state")
    positions = built.scene.state.x.to_numpy()[: built.scene.particle_count()]
    asset_positions = positions[built.asset_range.start : built.asset_range.stop]
    center = asset_positions.mean(axis=0)
    displacement = asset_positions - built.initial_positions
    displacement_norms = np.sqrt((displacement * displacement).sum(axis=1))
    contact_stats = built.scene.contact_stats()

    print("example asset_deformable_drop_3d")
    print("backend cuda")
    print(f"asset_path {args.asset_path}")
    print(f"sampling_mode {args.sampling_mode}")
    print(f"particles {built.scene.particle_count()}")
    print(f"asset_particles {built.asset_range.count}")
    print(f"steps {steps}")
    print(f"simulated_seconds {steps * args.dt:.6f}")
    print(f"softness {args.softness:.6f}")
    print(f"shape_matching_stiffness {built.shape_matching_stiffness:.6f}")
    print(f"asset_spacing {args.asset_spacing:.6f}")
    print(f"particle_radius {args.particle_radius:.6f}")
    print(f"particle_mass {args.particle_mass:.6f}")
    print(f"contact_compliance {args.contact_compliance:.6e}")
    print(f"contact_damping_beta {args.contact_damping_beta:.6e}")
    print(f"center_x {float(center[0]):.6f}")
    print(f"center_y {float(center[1]):.6f}")
    print(f"center_z {float(center[2]):.6f}")
    print(f"min_y {float(asset_positions[:, 1].min()):.6f}")
    print(f"max_y {float(asset_positions[:, 1].max()):.6f}")
    print(f"max_particle_displacement {float(displacement_norms.max()):.6e}")
    print(f"avg_particle_displacement {float(displacement_norms.mean()):.6e}")
    print(f"current_contacts {contact_stats['current_contacts']}")
    print(f"max_contacts_seen {contact_stats['max_contacts_seen']}")
    print(f"contact_overflows {contact_stats['contact_overflows']}")
    print(f"show_window {args.show_window}")
    print(f"render_backend {args.render_backend}")
    print(f"keep_open {args.keep_open}")
    print(f"realtime {args.realtime}")


def main() -> None:
    args = parse_args()
    validate_args(args)
    init_taichi_cuda()
    steps = simulation_steps(args)

    if args.show_window:
        renderer_cls = GenesisStyleParticleRenderer if args.render_backend == "genesis" else GGUIParticleRenderer
        renderer = renderer_cls(
            ParticleRenderConfig(
                title="XPBD Deformable Asset Drop",
                camera_position=(1.35, 1.05, 1.35),
                camera_lookat=(0.50, 0.45, 0.50),
                particle_radius=args.particle_radius,
            ),
            show_window=True,
        )
        try:
            built = run_windowed_simulation(renderer, args, steps)
        finally:
            renderer.destroy()
    else:
        built = run_headless_simulation(args, steps)

    print_stats(built, args, steps)


if __name__ == "__main__":
    main()
