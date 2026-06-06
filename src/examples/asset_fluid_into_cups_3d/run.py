"""Pour a particle fluid between two mesh-sampled cup assets."""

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
from xpbd.scene import AssetTransform, ParticleRange, Scene, SceneConfig


FLUID_PHASE = 1
SOLID_PHASE = 2


@dataclass
class BuiltAssetCupsScene:
    scene: Scene
    pouring_cup_range: ParticleRange
    receiving_cup_range: ParticleRange
    fluid_range: ParticleRange
    rest_density: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--dt", type=float, default=1.0 / 120.0)
    parser.add_argument("--substeps", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--gravity-y", type=float, default=-9.81)
    parser.add_argument("--fluid-nx", type=int, default=5)
    parser.add_argument("--fluid-ny", type=int, default=17)
    parser.add_argument("--fluid-nz", type=int, default=5)
    parser.add_argument("--fluid-spacing", type=float, default=0.01)
    parser.add_argument("--fluid-radius", type=float, default=0.005)
    parser.add_argument("--fluid-mass", type=float, default=0.002)
    parser.add_argument("--kernel-radius", type=float, default=0.036)
    parser.add_argument("--density-compliance", type=float, default=1.0e-4)
    parser.add_argument("--density-sor", type=float, default=1.0)
    parser.add_argument("--artificial-pressure-k", type=float, default=1.0e-5)
    parser.add_argument("--artificial-pressure-delta-q", type=float, default=0.1)
    parser.add_argument("--asset-spacing", type=float, default=0.005)
    parser.add_argument("--asset-scale", type=float, default=0.18)
    parser.add_argument("--solid-radius", type=float, default=0.005)
    parser.add_argument("--solid-opacity", type=float, default=0.5)
    parser.add_argument("--solid-mass", type=float, default=0.04)
    parser.add_argument("--solid-density-scale", type=float, default=1.0)
    parser.add_argument("--contact-compliance", type=float, default=0.0)
    parser.add_argument("--pour-angle", type=float, default=1.15)
    parser.add_argument("--pour-angular-velocity", type=float, default=-0.35)
    parser.add_argument("--max-particles-per-cell", type=int, default=128)
    parser.add_argument("--max-neighbors", type=int, default=512)
    parser.add_argument("--max-pair-contacts", type=int, default=524288)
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
    for name in (
        "fluid_spacing",
        "fluid_radius",
        "fluid_mass",
        "kernel_radius",
        "asset_spacing",
        "asset_scale",
        "solid_radius",
        "solid_mass",
        "max_particles_per_cell",
        "max_neighbors",
        "max_pair_contacts",
    ):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.keep_open and not args.show_window:
        raise ValueError("--keep-open requires --show-window")
    if args.solid_opacity < 0.0 or args.solid_opacity > 1.0:
        raise ValueError("--solid-opacity must be between 0 and 1")
    if args.artificial_pressure_k < 0.0:
        raise ValueError("--artificial-pressure-k must be non-negative")
    if args.artificial_pressure_delta_q <= 0.0:
        raise ValueError("--artificial-pressure-delta-q must be positive")


def simulation_steps(args: argparse.Namespace) -> int:
    if args.duration is None:
        return args.steps
    return math.ceil(args.duration / args.dt)


def build_scene(args: argparse.Namespace) -> BuiltAssetCupsScene:
    cup_path = PROJECT_ROOT / "src" / "examples" / "assets" / "cup.glb"
    scene = Scene(
        SceneConfig(
            solver=SolverConfig(
                dt=args.dt,
                substeps=args.substeps,
                iterations=args.iterations,
                gravity_y=args.gravity_y,
            ),
            grid_shape=(48, 48, 36),
            max_particles_per_cell=args.max_particles_per_cell,
            max_neighbors_per_particle=args.max_neighbors,
            max_particle_pair_contacts=args.max_pair_contacts,
            grid_origin=(0.0, 0.0, 0.0),
        )
    )

    pouring_cup = scene.add_rigid_asset(
        path=str(cup_path),
        sampling_mode="solid",
        spacing=args.asset_spacing,
        particle_mass=args.solid_mass,
        particle_radius=args.solid_radius,
        phase=SOLID_PHASE,
        motion="kinematic",
        transform=AssetTransform(
            translation=(0.2, 0.50, 0.45),
            rotation_euler=(0.0, 0.0, 0.0),
            scale=args.asset_scale,
            angular_velocity=(0.0, 0.0, args.pour_angular_velocity),
        ),
        shape_matching_stiffness=1.0,
        name="kinematic_pouring_cup_asset",
    )
    receiving_cup = scene.add_rigid_asset(
        path=str(cup_path),
        sampling_mode="solid",
        spacing=args.asset_spacing,
        particle_mass=args.solid_mass,
        particle_radius=args.solid_radius,
        phase=SOLID_PHASE,
        motion="fixed",
        transform=AssetTransform(
            translation=(0.78, 0.22, 0.45),
            rotation_euler=(0.0, 0.0, 0.0),
            scale=args.asset_scale,
        ),
        shape_matching_stiffness=1.0,
        name="fixed_receiving_cup_asset",
    )
    fluid = scene.add_fluid_block(
        shape=(args.fluid_nx, args.fluid_ny, args.fluid_nz),
        origin=(0.2, 0.64, 0.45),
        spacing=args.fluid_spacing,
        particle_mass=args.fluid_mass,
        particle_radius=args.fluid_radius,
        kernel_radius=args.kernel_radius,
        density_compliance=args.density_compliance,
        density_sor=args.density_sor,
        artificial_pressure_k=args.artificial_pressure_k,
        artificial_pressure_delta_q=args.artificial_pressure_delta_q,
        phase=FLUID_PHASE,
        name="fluid_near_pouring_cup",
    )
    scene.add_fluid_density_support(
        phase=SOLID_PHASE,
        particle_mass=args.solid_mass,
        sampling_scale=args.solid_density_scale,
    )
    scene.add_particle_pair_contact(
        phase_a=FLUID_PHASE,
        phase_b=SOLID_PHASE,
        radius_a=args.fluid_radius,
        radius_b=args.solid_radius,
        compliance=args.contact_compliance,
    )
    scene.add_static_box_collider(
        min_corner=(0.0, 0.0, 0.0),
        max_corner=(1.15, 1.20, 0.90),
        particle_radius=args.fluid_radius,
        compliance=0.0,
        name="safety_bounds",
    )
    scene.build()

    if (
        scene.simulation is None
        or pouring_cup.range is None
        or receiving_cup.range is None
        or fluid.range is None
        or scene.simulation.fluid_params is None
    ):
        raise RuntimeError("asset-fluid cups scene did not build")

    return BuiltAssetCupsScene(
        scene=scene,
        pouring_cup_range=pouring_cup.range,
        receiving_cup_range=receiving_cup.range,
        fluid_range=fluid.range,
        rest_density=scene.simulation.fluid_params.rest_density,
    )


def make_render_buffers(
    built: BuiltAssetCupsScene,
) -> tuple[ParticleRangeRenderBuffer, ParticleRangeRenderBuffer, ParticleRangeRenderBuffer]:
    if built.scene.state is None:
        raise RuntimeError("scene has no state")
    return (
        ParticleRangeRenderBuffer(built.pouring_cup_range.count, built.scene.state),
        ParticleRangeRenderBuffer(built.receiving_cup_range.count, built.scene.state),
        ParticleRangeRenderBuffer(built.fluid_range.count, built.scene.state),
    )


def draw_scene(
    renderer: GGUIParticleRenderer,
    built: BuiltAssetCupsScene,
    pouring_buffer: ParticleRangeRenderBuffer,
    receiving_buffer: ParticleRangeRenderBuffer,
    fluid_buffer: ParticleRangeRenderBuffer,
    args: argparse.Namespace,
) -> None:
    pouring_buffer.copy_from(built.pouring_cup_range.start, built.pouring_cup_range.count)
    receiving_buffer.copy_from(built.receiving_cup_range.start, built.receiving_cup_range.count)
    fluid_buffer.copy_from(built.fluid_range.start, built.fluid_range.count)

    renderer.begin_frame()
    renderer.draw_particle_field(
        pouring_buffer.centers,
        built.pouring_cup_range.count,
        radius=args.solid_radius * 0.7,
        color=(0.88, 0.62, 0.24),
        opacity=args.solid_opacity,
    )
    renderer.draw_particle_field(
        receiving_buffer.centers,
        built.receiving_cup_range.count,
        radius=args.solid_radius * 0.7,
        color=(0.55, 0.58, 0.64),
        opacity=args.solid_opacity,
    )
    renderer.draw_particle_field(
        fluid_buffer.centers,
        built.fluid_range.count,
        radius=args.fluid_radius,
        color=(0.05, 0.52, 1.0),
    )
    renderer.end_frame()
    renderer.show()


def run_windowed_simulation(
    renderer: GGUIParticleRenderer,
    args: argparse.Namespace,
    steps: int,
) -> BuiltAssetCupsScene:
    built = build_scene(args)
    pouring_buffer, receiving_buffer, fluid_buffer = make_render_buffers(built)

    def reset() -> None:
        nonlocal built, pouring_buffer, receiving_buffer, fluid_buffer
        built = build_scene(args)
        pouring_buffer, receiving_buffer, fluid_buffer = make_render_buffers(built)

    def step() -> None:
        built.scene.step()

    def draw() -> None:
        draw_scene(
            renderer,
            built,
            pouring_buffer,
            receiving_buffer,
            fluid_buffer,
            args,
        )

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


def run_headless_simulation(args: argparse.Namespace, steps: int) -> BuiltAssetCupsScene:
    built = build_scene(args)
    for _ in range(steps):
        built.scene.step()
    return built


def print_stats(built: BuiltAssetCupsScene, args: argparse.Namespace, steps: int) -> None:
    scene = built.scene
    if scene.state is None:
        raise RuntimeError("scene has no state")
    positions = scene.state.x.to_numpy()[: scene.particle_count()]
    fluid_positions = positions[built.fluid_range.start : built.fluid_range.stop]
    density_stats = scene.density_error_stats()
    pair_stats = scene.particle_pair_contact_stats()
    spatial_stats = scene.spatial_hash_stats()

    print("example asset_fluid_into_cups_3d")
    print("backend cuda")
    print(f"particles {scene.particle_count()}")
    print(f"pouring_cup_particles {built.pouring_cup_range.count}")
    print(f"receiving_cup_particles {built.receiving_cup_range.count}")
    print(f"fluid_particles {built.fluid_range.count}")
    print(f"steps {steps}")
    print(f"rest_density {built.rest_density:.6f}")
    print(f"avg_density_error {density_stats['avg_density_error']:.6e}")
    print(f"avg_density_violation {density_stats['avg_density_violation']:.6e}")
    print(f"max_density_violation {density_stats['max_density_violation']:.6e}")
    print(f"artificial_pressure_k {args.artificial_pressure_k:.6e}")
    print(f"artificial_pressure_delta_q {args.artificial_pressure_delta_q:.6e}")
    print(f"max_pair_contacts_seen {pair_stats['max_pair_contacts_seen']}")
    print(f"pair_contact_overflows {pair_stats['pair_contact_overflows']}")
    print(f"cell_overflows {spatial_stats['cell_overflows']}")
    print(f"neighbor_overflows {spatial_stats['neighbor_overflows']}")
    print(f"fluid_min_y {float(fluid_positions[:, 1].min()):.6f}")
    print(f"fluid_max_y {float(fluid_positions[:, 1].max()):.6f}")


def main() -> None:
    args = parse_args()
    validate_args(args)
    init_taichi_cuda()
    steps = simulation_steps(args)

    if args.show_window:
        renderer = GGUIParticleRenderer(
            ParticleRenderConfig(
                title="XPBD Asset Fluid Into Cups",
                camera_position=(1.35, 1.05, 1.25),
                camera_lookat=(0.56, 0.42, 0.45),
                particle_radius=args.fluid_radius,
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
