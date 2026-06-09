"""Pour fluid between two cup.glb tetrahedral XPBD shell cups."""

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
from xpbd.render.genesis_style_particles import GenesisStyleParticleRenderer
from xpbd.scene import AssetTransform, ParticleRange, Scene, SceneConfig
from xpbd.scene.controllers import SoftBodyFrameController


FLUID_PHASE = 1
SOLID_PHASE = 2
DEFAULT_CUP_PATH = PROJECT_ROOT / "src" / "examples" / "assets" / "cup.glb"


@dataclass
class BuiltAssetTetrahedralPouringCupsScene:
    scene: Scene
    pouring_cup_range: ParticleRange
    receiving_cup_range: ParticleRange
    fluid_range: ParticleRange
    rest_density: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-path", type=Path, default=DEFAULT_CUP_PATH)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--dt", type=float, default=1.0 / 120.0)
    parser.add_argument("--substeps", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=28)
    parser.add_argument("--gravity-y", type=float, default=-9.81)
    parser.add_argument("--asset-scale", type=float, default=0.12)
    parser.add_argument("--voxel-pitch", type=float, default=0.01)
    parser.add_argument("--cup-density", type=float, default=950.0)
    parser.add_argument("--youngs-modulus", type=float, default=1.0e5)
    parser.add_argument("--poisson-ratio", type=float, default=0.32)
    parser.add_argument("--cup-damping-beta", type=float, default=0.06)
    parser.add_argument("--fluid-nx", type=int, default=6)
    parser.add_argument("--fluid-ny", type=int, default=25)
    parser.add_argument("--fluid-nz", type=int, default=6)
    parser.add_argument("--fluid-spacing", type=float, default=0.01)
    parser.add_argument("--fluid-radius", type=float, default=0.005)
    parser.add_argument("--fluid-mass", type=float, default=0.001)
    parser.add_argument("--kernel-radius", type=float, default=0.03)
    parser.add_argument("--density-compliance", type=float, default=1.0e-6)
    parser.add_argument("--density-sor", "--density-relaxation", dest="density_sor", type=float, default=0.2)
    parser.add_argument(
        "--density-damping-beta",
        "--fluid-viscosity",
        dest="density_damping_beta",
        type=float,
        default=5000.0,
    )
    parser.add_argument("--artificial-pressure-k", type=float, default=0.0)
    parser.add_argument("--artificial-pressure-delta-q", type=float, default=0.1)
    parser.add_argument("--solid-radius", type=float, default=0.01)
    parser.add_argument("--solid-opacity", type=float, default=0.2)
    parser.add_argument("--fluid-opacity", type=float, default=0.72)
    parser.add_argument("--contact-compliance", type=float, default=1.0e-6)
    parser.add_argument("--contact-damping-beta", type=float, default=5000.0)
    parser.add_argument("--pour-angular-velocity", type=float, default=-1.0)
    parser.add_argument("--max-particles-per-cell", type=int, default=512)
    parser.add_argument("--max-neighbors", type=int, default=512)
    parser.add_argument("--max-pair-contacts", type=int, default=524288)
    parser.add_argument("--show-window", action="store_true")
    parser.add_argument("--render-backend", choices=("genesis", "ggui"), default="genesis")
    parser.add_argument("--keep-open", action="store_true")
    parser.add_argument("--realtime", action="store_true")
    return parser.parse_args()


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
        "asset_scale",
        "voxel_pitch",
        "cup_density",
        "youngs_modulus",
        "fluid_spacing",
        "fluid_radius",
        "fluid_mass",
        "kernel_radius",
        "solid_radius",
    ):
        if getattr(args, name) <= 0.0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.poisson_ratio < 0.0 or args.poisson_ratio >= 0.49:
        raise ValueError("--poisson-ratio must be in [0, 0.49)")
    for name in (
        "cup_damping_beta",
        "density_compliance",
        "density_damping_beta",
        "artificial_pressure_k",
        "contact_compliance",
        "contact_damping_beta",
    ):
        if getattr(args, name) < 0.0:
            raise ValueError(f"--{name.replace('_', '-')} must be non-negative")
    if args.artificial_pressure_delta_q <= 0.0:
        raise ValueError("--artificial-pressure-delta-q must be positive")
    if min(args.fluid_nx, args.fluid_ny, args.fluid_nz) < 1:
        raise ValueError("fluid dimensions must be positive")
    if min(args.max_particles_per_cell, args.max_neighbors, args.max_pair_contacts) < 1:
        raise ValueError("capacity parameters must be positive")
    if args.solid_opacity < 0.0 or args.solid_opacity > 1.0:
        raise ValueError("--solid-opacity must be between 0 and 1")
    if args.fluid_opacity < 0.0 or args.fluid_opacity > 1.0:
        raise ValueError("--fluid-opacity must be between 0 and 1")
    if args.keep_open and not args.show_window:
        raise ValueError("--keep-open requires --show-window")


def simulation_steps(args: argparse.Namespace) -> int:
    if args.duration is None:
        return args.steps
    return math.ceil(args.duration / args.dt)


def pouring_cup_transform(args: argparse.Namespace) -> AssetTransform:
    return AssetTransform(
        translation=(0.2, 0.5, 0.45),
        rotation_euler=(0.0, 0.0, 0.0),
        scale=args.asset_scale,
        angular_velocity=(0.0, 0.0, args.pour_angular_velocity),
    )


def receiving_cup_transform(args: argparse.Namespace) -> AssetTransform:
    return AssetTransform(
        translation=(0.4, 0.2, 0.45),
        rotation_euler=(0.0, 0.0, 0.0),
        scale=args.asset_scale,
    )


def build_scene(args: argparse.Namespace) -> BuiltAssetTetrahedralPouringCupsScene:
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
            grid_origin=(-0.25, -0.15, 0.0),
        )
    )
    pouring_cup = scene.add_tetrahedral_shell_asset(
        path=str(args.asset_path),
        voxel_pitch=args.voxel_pitch,
        density=args.cup_density,
        youngs_modulus=args.youngs_modulus,
        poisson_ratio=args.poisson_ratio,
        damping_beta=args.cup_damping_beta,
        phase=SOLID_PHASE,
        fix_bottom=False,
        transform=pouring_cup_transform(args),
        name="tetrahedral_pouring_cup",
    )
    receiving_cup = scene.add_tetrahedral_shell_asset(
        path=str(args.asset_path),
        voxel_pitch=args.voxel_pitch,
        density=args.cup_density,
        youngs_modulus=args.youngs_modulus,
        poisson_ratio=args.poisson_ratio,
        damping_beta=args.cup_damping_beta,
        phase=SOLID_PHASE,
        fix_bottom=False,
        transform=receiving_cup_transform(args),
        name="tetrahedral_receiving_cup",
    )
    fluid = scene.add_fluid_block(
        shape=(args.fluid_nx, args.fluid_ny, args.fluid_nz),
        origin=(0.15, 0.5, 0.4),
        spacing=args.fluid_spacing,
        particle_mass=args.fluid_mass,
        particle_radius=args.fluid_radius,
        kernel_radius=args.kernel_radius,
        density_compliance=args.density_compliance,
        density_sor=args.density_sor,
        density_damping_beta=args.density_damping_beta,
        artificial_pressure_k=args.artificial_pressure_k,
        artificial_pressure_delta_q=args.artificial_pressure_delta_q,
        phase=FLUID_PHASE,
        name="fluid_near_tetrahedral_pouring_cup",
    )
    scene.add_particle_pair_contact(
        phase_a=FLUID_PHASE,
        phase_b=SOLID_PHASE,
        radius_a=args.fluid_radius,
        radius_b=args.solid_radius,
        compliance=args.contact_compliance,
        damping_beta=args.contact_damping_beta,
    )
    scene.add_static_box_collider(
        min_corner=(0.0, 0.0, 0.0),
        max_corner=(1.15, 1.20, 0.90),
        particle_radius=args.fluid_radius,
        compliance=0.0,
        damping_beta=args.contact_damping_beta,
        name="safety_bounds",
    )
    scene.build()

    if (
        scene.state is None
        or scene.simulation is None
        or pouring_cup.range is None
        or receiving_cup.range is None
        or fluid.range is None
        or scene.simulation.fluid_params is None
    ):
        raise RuntimeError("tetrahedral shell pouring cups scene did not build")

    _attach_fixed_frame_controller(scene, pouring_cup.range, pouring_cup_transform(args))
    _attach_fixed_frame_controller(scene, receiving_cup.range, receiving_cup_transform(args))

    return BuiltAssetTetrahedralPouringCupsScene(
        scene=scene,
        pouring_cup_range=pouring_cup.range,
        receiving_cup_range=receiving_cup.range,
        fluid_range=fluid.range,
        rest_density=scene.simulation.fluid_params.rest_density,
    )


def _attach_fixed_frame_controller(
    scene: Scene,
    particle_range: ParticleRange,
    transform: AssetTransform,
) -> None:
    assert scene.state is not None
    assert scene.simulation is not None
    positions = scene.state.x.to_numpy()[
        particle_range.start : particle_range.stop
    ].copy()
    controller = SoftBodyFrameController(
        state=scene.state,
        particle_range=particle_range,
        local_positions=positions,
        transform=AssetTransform(angular_velocity=transform.angular_velocity),
        lock_translation=True,
        lock_rotation=True,
    )
    scene.simulation.post_predict_controllers = (
        scene.simulation.post_predict_controllers + (controller,)
    )
    scene.simulation.post_solve_controllers = (
        scene.simulation.post_solve_controllers + (controller,)
    )


def make_render_buffers(
    built: BuiltAssetTetrahedralPouringCupsScene,
) -> tuple[ParticleRangeRenderBuffer, ParticleRangeRenderBuffer, ParticleRangeRenderBuffer]:
    if built.scene.state is None:
        raise RuntimeError("scene has no state")
    return (
        ParticleRangeRenderBuffer(built.pouring_cup_range.count, built.scene.state),
        ParticleRangeRenderBuffer(built.receiving_cup_range.count, built.scene.state),
        ParticleRangeRenderBuffer(built.fluid_range.count, built.scene.state),
    )


def draw_scene(
    renderer: GGUIParticleRenderer | GenesisStyleParticleRenderer,
    built: BuiltAssetTetrahedralPouringCupsScene,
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
        fluid_buffer.centers,
        built.fluid_range.count,
        radius=args.fluid_radius,
        color=(0.05, 0.52, 1.0),
        opacity=args.fluid_opacity,
    )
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
    renderer.end_frame()
    renderer.show()


def run_windowed_simulation(
    renderer: GGUIParticleRenderer | GenesisStyleParticleRenderer,
    args: argparse.Namespace,
    steps: int,
) -> BuiltAssetTetrahedralPouringCupsScene:
    built = build_scene(args)
    pouring_buffer, receiving_buffer, fluid_buffer = make_render_buffers(built)

    def reset() -> None:
        nonlocal built, pouring_buffer, receiving_buffer, fluid_buffer
        built = build_scene(args)
        pouring_buffer, receiving_buffer, fluid_buffer = make_render_buffers(built)

    def step() -> None:
        built.scene.step()

    def draw() -> None:
        draw_scene(renderer, built, pouring_buffer, receiving_buffer, fluid_buffer, args)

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


def run_headless_simulation(
    args: argparse.Namespace,
    steps: int,
) -> BuiltAssetTetrahedralPouringCupsScene:
    built = build_scene(args)
    for _ in range(steps):
        built.scene.step()
    return built


def print_stats(
    built: BuiltAssetTetrahedralPouringCupsScene,
    args: argparse.Namespace,
    steps: int,
) -> None:
    scene = built.scene
    state = scene.state
    if state is None:
        raise RuntimeError("scene has no state")
    positions = state.x.to_numpy()[: state.count()]
    fluid_positions = positions[built.fluid_range.start : built.fluid_range.stop]
    density_stats = scene.density_error_stats()
    pair_stats = scene.particle_pair_contact_stats()
    spatial_stats = scene.spatial_hash_stats()

    print("example asset_tetrahedral_shell_pouring_cups_3d")
    print("backend cuda")
    print("cup_model asset_tetrahedral_shell_fem_fixed_frame")
    print("pouring_algorithm fixed_frame_tetrahedral_source_cup")
    print("constraint_model tetrahedral_fem_strain_3d")
    print(f"particles {scene.particle_count()}")
    print(f"pouring_cup_particles {built.pouring_cup_range.count}")
    print(f"receiving_cup_particles {built.receiving_cup_range.count}")
    print(f"fluid_particles {built.fluid_range.count}")
    print(f"tetrahedral_strain_constraints {scene.tetrahedral_strain_constraint_count()}")
    print(f"steps {steps}")
    print(f"simulated_seconds {steps * args.dt:.6f}")
    print(f"rest_density {built.rest_density:.6f}")
    print(f"density_compliance {args.density_compliance:.6e}")
    print(f"density_sor {args.density_sor:.6e}")
    print(f"density_damping_beta {args.density_damping_beta:.6e}")
    print(f"artificial_pressure_k {args.artificial_pressure_k:.6e}")
    print(f"artificial_pressure_delta_q {args.artificial_pressure_delta_q:.6e}")
    print(f"contact_compliance {args.contact_compliance:.6e}")
    print(f"contact_damping_beta {args.contact_damping_beta:.6e}")
    print(f"pour_angular_velocity {args.pour_angular_velocity:.6e}")
    print(f"avg_density_error {density_stats['avg_density_error']:.6e}")
    print(f"max_density_error {density_stats['max_density_error']:.6e}")
    print(f"avg_density_violation {density_stats['avg_density_violation']:.6e}")
    print(f"max_density_violation {density_stats['max_density_violation']:.6e}")
    print(f"max_pair_contacts_seen {pair_stats['max_pair_contacts_seen']}")
    print(f"pair_contact_overflows {pair_stats['pair_contact_overflows']}")
    print(f"max_pair_contact_violation {pair_stats['max_pair_contact_violation']:.6e}")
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
        renderer_cls = GenesisStyleParticleRenderer if args.render_backend == "genesis" else GGUIParticleRenderer
        renderer = renderer_cls(
            ParticleRenderConfig(
                title="XPBD Tetrahedral Shell Pouring Cups",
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
