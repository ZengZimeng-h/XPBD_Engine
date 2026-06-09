"""Pour a 2D particle-fluid slice from one square box into an elastic box."""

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
from xpbd.scene import AssetTransform, ParticleRange, Scene, SceneConfig


FLUID_PHASE = 1
BOX_PHASE = 2


@dataclass
class BuiltSquareBoxPourScene:
    scene: Scene
    pouring_box_range: ParticleRange
    receiving_box_range: ParticleRange
    fluid_range: ParticleRange
    initial_pouring_box: np.ndarray
    initial_receiving_box: np.ndarray
    receiving_origin: tuple[float, float, float]
    receiving_size: float
    wall_thickness: float
    rest_density: float
    solid_density_mass: float


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--dt", type=float, default=1.0 / 120.0)
    parser.add_argument("--substeps", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--gravity-y", type=float, default=-9.81)

    parser.add_argument("--box-size", type=float, default=0.38)
    parser.add_argument("--wall-thickness", type=float, default=0.05)
    parser.add_argument("--box-segments", type=int, default=10)
    parser.add_argument("--box-thickness", type=float, default=0.05)
    parser.add_argument("--box-density", type=float, default=100.0)
    parser.add_argument("--youngs-modulus", type=float, default=1.0e5)
    parser.add_argument("--poisson-ratio", type=float, default=0.35)
    parser.add_argument("--box-damping-beta", type=float, default=0.12)

    parser.add_argument("--source-pivot-x", type=float, default=0.28)
    parser.add_argument("--source-pivot-y", type=float, default=0.62)
    parser.add_argument("--source-local-origin-x", type=float, default=-0.19)
    parser.add_argument("--source-local-origin-y", type=float, default=-0.055)
    parser.add_argument("--source-angular-velocity", type=float, default=-1.35)
    parser.add_argument("--source-stop-angle-degrees", type=float, default=-120.0)
    parser.add_argument("--receiving-origin-x", type=float, default=0.34)
    parser.add_argument("--receiving-origin-y", type=float, default=0.05)

    parser.add_argument("--fluid-nx", type=int, default=15)
    parser.add_argument("--fluid-ny", type=int, default=35)
    parser.add_argument("--fluid-spacing", type=float, default=0.01)
    parser.add_argument("--fluid-radius", type=float, default=0.005)
    parser.add_argument("--fluid-mass", type=float, default=0.001)
    parser.add_argument("--fluid-local-x", type=float, default=-0.115)
    parser.add_argument("--fluid-local-y", type=float, default=0.060)
    parser.add_argument("--kernel-radius", type=float, default=0.02)
    parser.add_argument("--density-compliance", type=float, default=1.0e-6)
    parser.add_argument("--density-damping-beta", type=float, default=1000.0)
    parser.add_argument("--density-sor", "--density-relaxation", dest="density_sor", type=float, default=0.2)
    parser.add_argument("--rest-density", type=float, default=None)

    parser.add_argument("--solid-radius", type=float, default=0.024)
    parser.add_argument("--solid-opacity", type=float, default=0.72)
    parser.add_argument("--solid-density-mass", type=float, default=0.01)
    parser.add_argument("--solid-density-scale", type=float, default=0.0)
    parser.add_argument("--contact-compliance", type=float, default=0.0)
    parser.add_argument("--contact-damping-beta", type=float, default=0.0)

    parser.add_argument("--grid-x", type=int, default=52)
    parser.add_argument("--grid-y", type=int, default=44)
    parser.add_argument("--grid-z", type=int, default=4)
    parser.add_argument("--grid-origin-x", type=float, default=-0.25)
    parser.add_argument("--grid-origin-y", type=float, default=-0.20)
    parser.add_argument("--grid-origin-z", type=float, default=-0.08)
    parser.add_argument("--max-particles-per-cell", type=int, default=96)
    parser.add_argument("--max-neighbors", type=int, default=256)
    parser.add_argument("--max-pair-contacts", type=int, default=65536)
    parser.add_argument("--show-window", action="store_true")
    parser.add_argument("--keep-open", action="store_true")
    parser.add_argument("--realtime", action="store_true")
    return parser.parse_args(argv)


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
        "box_size",
        "wall_thickness",
        "box_thickness",
        "box_density",
        "youngs_modulus",
        "fluid_spacing",
        "fluid_radius",
        "fluid_mass",
        "kernel_radius",
        "solid_radius",
    ):
        if getattr(args, name) <= 0.0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.wall_thickness >= args.box_size * 0.5:
        raise ValueError("--wall-thickness must be less than half --box-size")
    if args.box_segments < 2:
        raise ValueError("--box-segments must be at least 2")
    dx = args.box_size / float(args.box_segments)
    if args.wall_thickness + 1.0e-9 < 0.5 * dx:
        raise ValueError("--wall-thickness is too thin for --box-segments")
    if args.poisson_ratio < 0.0 or args.poisson_ratio >= 0.49:
        raise ValueError("--poisson-ratio must be in [0, 0.49)")
    for name in (
        "box_damping_beta",
        "density_compliance",
        "density_damping_beta",
        "solid_density_scale",
        "contact_compliance",
        "contact_damping_beta",
    ):
        if getattr(args, name) < 0.0:
            raise ValueError(f"--{name.replace('_', '-')} must be non-negative")
    if min(args.fluid_nx, args.fluid_ny) < 1:
        raise ValueError("fluid dimensions must be positive")
    if not math.isfinite(args.source_stop_angle_degrees):
        raise ValueError("--source-stop-angle-degrees must be finite")
    if args.source_angular_velocity < 0.0 and args.source_stop_angle_degrees > 0.0:
        raise ValueError("--source-stop-angle-degrees must be negative for negative angular velocity")
    if args.source_angular_velocity > 0.0 and args.source_stop_angle_degrees < 0.0:
        raise ValueError("--source-stop-angle-degrees must be positive for positive angular velocity")
    if args.density_sor <= 0.0:
        raise ValueError("--density-sor must be positive")
    if args.rest_density is not None and args.rest_density <= 0.0:
        raise ValueError("--rest-density must be positive")
    if args.solid_density_mass is not None and args.solid_density_mass <= 0.0:
        raise ValueError("--solid-density-mass must be positive")
    if min(args.grid_x, args.grid_y, args.grid_z) < 1:
        raise ValueError("grid dimensions must be positive")
    if min(args.max_particles_per_cell, args.max_neighbors, args.max_pair_contacts) < 1:
        raise ValueError("spatial/contact capacities must be positive")
    if args.keep_open and not args.show_window:
        raise ValueError("--keep-open requires --show-window")


def simulation_steps(args: argparse.Namespace) -> int:
    if args.duration is None:
        return args.steps
    return math.ceil(args.duration / args.dt)


def planar_rest_density(particle_mass: float, spacing: float, kernel_radius: float) -> float:
    extent = int(math.ceil(kernel_radius / spacing))
    rho = 0.0
    for iy in range(-extent, extent + 1):
        for ix in range(-extent, extent + 1):
            r2 = spacing * spacing * float(ix * ix + iy * iy)
            rho += particle_mass * poly6_reference(r2, kernel_radius)
    if rho <= 0.0:
        raise ValueError("planar fluid rest density must be positive")
    return rho


def poly6_reference(r2: float, h: float) -> float:
    h2 = h * h
    if r2 >= h2:
        return 0.0
    x = h2 - r2
    h3 = h * h * h
    h9 = h3 * h3 * h3
    return 1.566681471060845 * x * x * x / h9


def pouring_box_transform(args: argparse.Namespace) -> AssetTransform:
    stop_angle_z = math.radians(args.source_stop_angle_degrees)
    rotation_min_euler = None
    rotation_max_euler = None
    if args.source_angular_velocity < 0.0:
        rotation_min_euler = (0.0, 0.0, stop_angle_z)
    elif args.source_angular_velocity > 0.0:
        rotation_max_euler = (0.0, 0.0, stop_angle_z)
    return AssetTransform(
        translation=(args.source_pivot_x, args.source_pivot_y, 0.0),
        rotation_euler=(0.0, 0.0, 0.0),
        angular_velocity=(0.0, 0.0, args.source_angular_velocity),
        rotation_min_euler=rotation_min_euler,
        rotation_max_euler=rotation_max_euler,
    )


def pouring_box_angle_z(args: argparse.Namespace, simulated_seconds: float) -> float:
    angle = args.source_angular_velocity * simulated_seconds
    stop_angle = math.radians(args.source_stop_angle_degrees)
    if args.source_angular_velocity < 0.0:
        return max(angle, stop_angle)
    if args.source_angular_velocity > 0.0:
        return min(angle, stop_angle)
    return 0.0


def build_scene(args: argparse.Namespace) -> BuiltSquareBoxPourScene:
    rest_density = (
        args.rest_density
        if args.rest_density is not None
        else planar_rest_density(args.fluid_mass, args.fluid_spacing, args.kernel_radius)
    )
    solid_density_mass = (
        args.solid_density_mass
        if args.solid_density_mass is not None
        else args.fluid_mass
    )
    source_transform = pouring_box_transform(args)
    source_origin = (
        args.source_local_origin_x-0.25,
        args.source_local_origin_y+0.1,
        0.0,
    )
    receiving_origin = (
        args.receiving_origin_x+0.4,
        args.receiving_origin_y,
        0.0,
    )
    fluid_origin = (
        args.source_pivot_x + args.fluid_local_x-0.15,
        args.source_pivot_y + args.fluid_local_y+0.05,
        0.0,
    )

    scene = Scene(
        SceneConfig(
            solver=SolverConfig(
                dt=args.dt,
                substeps=args.substeps,
                iterations=args.iterations,
                gravity_y=args.gravity_y,
            ),
            grid_shape=(args.grid_x, args.grid_y, args.grid_z),
            max_particles_per_cell=args.max_particles_per_cell,
            max_neighbors_per_particle=args.max_neighbors,
            max_particle_pair_contacts=args.max_pair_contacts,
            grid_origin=(args.grid_origin_x, args.grid_origin_y, args.grid_origin_z),
        )
    )
    pouring_box = scene.add_triangular_fem_cup_2d(
        origin=source_origin,
        width=args.box_size,
        height=args.box_size,
        wall_thickness=args.wall_thickness,
        segments_x=args.box_segments,
        segments_y=args.box_segments,
        thickness=args.box_thickness,
        density=args.box_density,
        youngs_modulus=args.youngs_modulus,
        poisson_ratio=args.poisson_ratio,
        damping_beta=args.box_damping_beta,
        phase=BOX_PHASE,
        fix_bottom=False,
        motion="kinematic",
        transform=source_transform,
        name="kinematic_pouring_square_box_2d",
    )
    receiving_box = scene.add_triangular_fem_cup_2d(
        origin=receiving_origin,
        width=args.box_size,
        height=args.box_size,
        wall_thickness=args.wall_thickness,
        segments_x=args.box_segments,
        segments_y=args.box_segments,
        thickness=args.box_thickness,
        density=args.box_density,
        youngs_modulus=args.youngs_modulus,
        poisson_ratio=args.poisson_ratio,
        damping_beta=args.box_damping_beta,
        phase=BOX_PHASE,
        fix_bottom=True,
        motion="dynamic",
        name="elastic_receiving_square_box_2d",
    )
    fluid = scene.add_fluid_block(
        shape=(args.fluid_nx, args.fluid_ny, 1),
        origin=fluid_origin,
        spacing=args.fluid_spacing,
        particle_mass=args.fluid_mass,
        particle_radius=args.fluid_radius,
        kernel_radius=args.kernel_radius,
        density_compliance=args.density_compliance,
        density_damping_beta=args.density_damping_beta,
        density_sor=args.density_sor,
        rest_density=rest_density,
        phase=FLUID_PHASE,
        name="water_slice_inside_pouring_box",
    )
    scene.add_fluid_density_support(
        phase=BOX_PHASE,
        particle_mass=solid_density_mass,
        sampling_scale=args.solid_density_scale,
    )
    scene.add_particle_pair_contact(
        phase_a=FLUID_PHASE,
        phase_b=BOX_PHASE,
        radius_a=args.fluid_radius,
        radius_b=args.solid_radius,
        compliance=args.contact_compliance,
        damping_beta=args.contact_damping_beta,
    )
    scene.add_static_box_collider(
        min_corner=(-0.25, -0.20, -0.05),
        max_corner=(1.45, 1.25, 0.05),
        particle_radius=args.fluid_radius,
        compliance=0.0,
        damping_beta=args.contact_damping_beta,
        name="thin_2d_safety_bounds",
    )
    scene.build()

    if (
        scene.state is None
        or scene.simulation is None
        or pouring_box.range is None
        or receiving_box.range is None
        or fluid.range is None
    ):
        raise RuntimeError("square-box pour scene did not build")

    positions = scene.state.x.to_numpy()[: scene.particle_count()]
    return BuiltSquareBoxPourScene(
        scene=scene,
        pouring_box_range=pouring_box.range,
        receiving_box_range=receiving_box.range,
        fluid_range=fluid.range,
        initial_pouring_box=positions[pouring_box.range.start : pouring_box.range.stop].copy(),
        initial_receiving_box=positions[receiving_box.range.start : receiving_box.range.stop].copy(),
        receiving_origin=receiving_origin,
        receiving_size=args.box_size,
        wall_thickness=args.wall_thickness,
        rest_density=rest_density,
        solid_density_mass=solid_density_mass,
    )


def make_render_buffers(
    built: BuiltSquareBoxPourScene,
) -> tuple[ParticleRangeRenderBuffer, ParticleRangeRenderBuffer, ParticleRangeRenderBuffer]:
    if built.scene.state is None:
        raise RuntimeError("scene has no state")
    return (
        ParticleRangeRenderBuffer(built.pouring_box_range.count, built.scene.state),
        ParticleRangeRenderBuffer(built.receiving_box_range.count, built.scene.state),
        ParticleRangeRenderBuffer(built.fluid_range.count, built.scene.state),
    )


def draw_scene(
    renderer: GGUIParticleRenderer,
    built: BuiltSquareBoxPourScene,
    pouring_buffer: ParticleRangeRenderBuffer,
    receiving_buffer: ParticleRangeRenderBuffer,
    fluid_buffer: ParticleRangeRenderBuffer,
    args: argparse.Namespace,
) -> None:
    pouring_buffer.copy_from(built.pouring_box_range.start, built.pouring_box_range.count)
    receiving_buffer.copy_from(built.receiving_box_range.start, built.receiving_box_range.count)
    fluid_buffer.copy_from(built.fluid_range.start, built.fluid_range.count)

    renderer.begin_frame()
    renderer.draw_particle_field(
        pouring_buffer.centers,
        built.pouring_box_range.count,
        radius=args.solid_radius * 0.55,
        color=(0.62, 0.64, 0.70),
        opacity=args.solid_opacity,
    )
    renderer.draw_particle_field(
        receiving_buffer.centers,
        built.receiving_box_range.count,
        radius=args.solid_radius * 0.55,
        color=(0.92, 0.58, 0.18),
        opacity=args.solid_opacity,
    )
    renderer.draw_particle_field(
        fluid_buffer.centers,
        built.fluid_range.count,
        radius=args.fluid_radius,
        color=(0.10, 0.48, 1.0),
    )
    renderer.end_frame()
    renderer.show()


def run_windowed_simulation(
    renderer: GGUIParticleRenderer,
    args: argparse.Namespace,
    steps: int,
) -> BuiltSquareBoxPourScene:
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
) -> BuiltSquareBoxPourScene:
    built = build_scene(args)
    for _ in range(steps):
        built.scene.step()
    return built


def print_stats(
    built: BuiltSquareBoxPourScene,
    args: argparse.Namespace,
    steps: int,
) -> None:
    scene = built.scene
    state = scene.state
    if state is None:
        raise RuntimeError("scene has no state")

    positions = state.x.to_numpy()[: state.count()]
    pouring_positions = positions[built.pouring_box_range.start : built.pouring_box_range.stop]
    receiving_positions = positions[built.receiving_box_range.start : built.receiving_box_range.stop]
    fluid_positions = positions[built.fluid_range.start : built.fluid_range.stop]

    receiving_delta = receiving_positions - built.initial_receiving_box
    receiving_displacement = np.sqrt((receiving_delta * receiving_delta).sum(axis=1))
    receiving_fixed_mask = np.isclose(
        built.initial_receiving_box[:, 1],
        built.initial_receiving_box[:, 1].min(),
    )
    receiving_mobile_mask = ~receiving_fixed_mask
    receiving_fixed_max = (
        float(receiving_displacement[receiving_fixed_mask].max())
        if np.any(receiving_fixed_mask)
        else 0.0
    )
    receiving_mobile_max = (
        float(receiving_displacement[receiving_mobile_mask].max())
        if np.any(receiving_mobile_mask)
        else 0.0
    )
    pouring_delta = pouring_positions - built.initial_pouring_box
    pouring_displacement = np.sqrt((pouring_delta * pouring_delta).sum(axis=1))

    inner_min_x = built.receiving_origin[0] + built.wall_thickness
    inner_max_x = built.receiving_origin[0] + built.receiving_size - built.wall_thickness
    inner_min_y = built.receiving_origin[1] + built.wall_thickness
    inner_max_y = built.receiving_origin[1] + built.receiving_size
    inside_receiving_box = (
        (fluid_positions[:, 0] >= inner_min_x - args.fluid_radius)
        & (fluid_positions[:, 0] <= inner_max_x + args.fluid_radius)
        & (fluid_positions[:, 1] >= inner_min_y - args.fluid_radius)
        & (fluid_positions[:, 1] <= inner_max_y + args.fluid_radius)
    )

    density_stats = scene.density_error_stats()
    pair_contact_stats = scene.particle_pair_contact_stats()
    spatial_stats = scene.spatial_hash_stats()
    static_contact_stats = scene.contact_stats()
    simulated_seconds = steps * args.dt
    pouring_angle_z = pouring_box_angle_z(args, simulated_seconds)

    print("example square_box_pour_elastic_box_2d")
    print("backend cuda")
    print("source_box_model kinematic_triangular_fem_square_box_2d")
    print("receiving_box_model dynamic_triangular_fem_square_box_2d")
    print("fluid_model single_layer_xpbd_density")
    print(f"particles {state.count()}")
    print(f"pouring_box_particles {built.pouring_box_range.count}")
    print(f"receiving_box_particles {built.receiving_box_range.count}")
    print(f"fluid_particles {built.fluid_range.count}")
    print(f"triangle_strain_constraints {scene.triangle_strain_constraint_count()}")
    print(f"tetrahedral_strain_constraints {scene.tetrahedral_strain_constraint_count()}")
    print(f"distance_constraints {scene.distance_constraint_count()}")
    print(f"shape_matching_constraints {scene.shape_matching_constraint_count()}")
    print(f"steps {steps}")
    print(f"simulated_seconds {simulated_seconds:.6f}")
    print(f"iterations {args.iterations}")
    print(f"substeps {args.substeps}")
    print(f"box_size {args.box_size:.6e}")
    print(f"wall_thickness {args.wall_thickness:.6e}")
    print(f"youngs_modulus {args.youngs_modulus:.6e}")
    print(f"poisson_ratio {args.poisson_ratio:.6e}")
    print(f"box_damping_beta {args.box_damping_beta:.6e}")
    print(f"source_angular_velocity {args.source_angular_velocity:.6e}")
    print(f"source_stop_angle_degrees {args.source_stop_angle_degrees:.6e}")
    print(f"pouring_box_angle_z {pouring_angle_z:.6e}")
    print(f"fluid_particle_mass {args.fluid_mass:.9e}")
    print(f"fluid_total_mass {args.fluid_mass * built.fluid_range.count:.9e}")
    print(f"kernel_radius {args.kernel_radius:.6e}")
    print(f"density_compliance {args.density_compliance:.6e}")
    print(f"density_damping_beta {args.density_damping_beta:.6e}")
    print(f"density_sor {args.density_sor:.6e}")
    print(f"solid_density_mass {built.solid_density_mass:.6e}")
    print(f"solid_density_scale {args.solid_density_scale:.6e}")
    print(f"rest_density {built.rest_density:.6e}")
    print(f"avg_density_error {density_stats['avg_density_error']:.6e}")
    print(f"max_density_error {density_stats['max_density_error']:.6e}")
    print(f"fluid_min_y {float(fluid_positions[:, 1].min()):.6f}")
    print(f"fluid_max_y {float(fluid_positions[:, 1].max()):.6f}")
    print(f"fluid_in_receiving_box_particles {int(inside_receiving_box.sum())}")
    print(f"pouring_box_max_displacement {float(pouring_displacement.max()):.6e}")
    print(f"receiving_box_fixed_max_displacement {receiving_fixed_max:.6e}")
    print(f"receiving_box_mobile_max_displacement {receiving_mobile_max:.6e}")
    print(f"receiving_box_min_y {float(receiving_positions[:, 1].min()):.6f}")
    print(f"receiving_box_max_y {float(receiving_positions[:, 1].max()):.6f}")
    print(f"max_pair_contacts_seen {pair_contact_stats['max_pair_contacts_seen']}")
    print(f"pair_contact_overflows {pair_contact_stats['pair_contact_overflows']}")
    print(f"max_pair_contact_violation {pair_contact_stats['max_pair_contact_violation']:.6e}")
    print(f"max_static_contacts_seen {static_contact_stats['max_contacts_seen']}")
    print(f"static_contact_overflows {static_contact_stats['contact_overflows']}")
    print(f"cell_overflows {spatial_stats['cell_overflows']}")
    print(f"neighbor_overflows {spatial_stats['neighbor_overflows']}")
    print(f"show_window {args.show_window}")
    print(f"keep_open {args.keep_open}")
    print(f"realtime {args.realtime}")


def main() -> None:
    args = parse_args()
    validate_args(args)
    init_taichi_cuda()

    steps = simulation_steps(args)
    if args.show_window:
        renderer = GGUIParticleRenderer(
            ParticleRenderConfig(
                title="XPBD 2D Square Box Pour Into Elastic Box",
                camera_position=(0.62, 0.46, 2.40),
                camera_lookat=(0.62, 0.46, 0.0),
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
