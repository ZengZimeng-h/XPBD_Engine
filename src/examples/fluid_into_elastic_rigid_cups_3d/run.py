"""Compare fluid falling into an elastic cup and a rigid pinned cup."""

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import taichi as ti

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from xpbd.core.config import SolverConfig
from xpbd.core.runtime import init_taichi_cuda
from xpbd.core.state import SimulationState
from xpbd.render.ggui_particles import (
    GGUIParticleRenderer,
    ParticleRangeRenderBuffer,
    ParticleRenderConfig,
)
from xpbd.render.genesis_style_particles import GenesisStyleParticleRenderer
from xpbd.scene import ParticleRange, Scene, SceneConfig


FLUID_PHASE = 1
SOLID_PHASE = 2


@dataclass(frozen=True)
class CupBounds:
    min_corner: tuple[float, float, float]
    max_corner: tuple[float, float, float]


@ti.data_oriented
class PinnedParticleRange:
    """Example-level rigid kinematic particle shell.

    The rigid cup uses the same generic particle shell as the elastic cup, but
    this helper pins all particles by setting inv_mass to zero. This keeps the
    core engine generic: the solver still sees particles, constraints, density
    support, and pair contacts.
    """

    def __init__(
        self,
        state: SimulationState,
        particle_range: ParticleRange,
        rest_positions: np.ndarray,
    ):
        self.state = state
        self.start = int(particle_range.start)
        self.count = int(particle_range.count)
        self.rest_positions = ti.Vector.field(3, dtype=ti.f32, shape=self.count)
        self.rest_positions.from_numpy(np.asarray(rest_positions, dtype=np.float32))
        self.pin()

    @ti.kernel
    def pin(self):
        zero = ti.Vector([0.0, 0.0, 0.0])
        for local_i in range(self.count):
            i = self.start + local_i
            p = self.rest_positions[local_i]
            self.state.x[i] = p
            self.state.x_prev[i] = p
            self.state.v[i] = zero
            self.state.inv_mass[i] = 0.0


if __import__("os").environ.get("XPBD_BACKEND", "").lower() == "warp":
    from warp_xpbd.scene.controllers import PinnedParticleRange


@dataclass
class BuiltCupsScene:
    scene: Scene
    elastic_cup_range: ParticleRange
    rigid_cup_range: ParticleRange
    elastic_fluid_range: ParticleRange
    rigid_fluid_range: ParticleRange
    elastic_cup_bounds: CupBounds
    rigid_cup_bounds: CupBounds
    initial_elastic_cup: np.ndarray
    initial_rigid_cup: np.ndarray
    rigid_pin: PinnedParticleRange
    rest_density: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--dt", type=float, default=1.0 / 120.0)
    parser.add_argument("--substeps", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--gravity-y", type=float, default=-9.81)
    parser.add_argument("--fluid-nx", type=int, default=8)
    parser.add_argument("--fluid-ny", type=int, default=16)
    parser.add_argument("--fluid-nz", type=int, default=16)
    parser.add_argument("--fluid-spacing", type=float, default=0.01375)
    parser.add_argument("--fluid-radius", type=float, default=0.0075)
    parser.add_argument("--fluid-mass", type=float, default=0.021875)
    parser.add_argument("--kernel-radius", type=float, default=0.0275)
    parser.add_argument("--density-compliance", type=float, default=1.0e-4)
    parser.add_argument("--density-damping-beta", type=float, default=0.0)
    parser.add_argument("--artificial-pressure-k", type=float, default=1.0e-5)
    parser.add_argument("--artificial-pressure-delta-q", type=float, default=0.1)
    parser.add_argument("--density-sor", "--density-relaxation", dest="density_sor", type=float, default=0.2)
    parser.add_argument("--rest-density", type=float, default=None)
    parser.add_argument("--box-spacing", type=float, default=0.01875)
    parser.add_argument("--solid-radius", type=float, default=0.011)
    parser.add_argument("--solid-opacity", type=float, default=0.5)
    parser.add_argument("--solid-mass", type=float, default=0.0625)
    parser.add_argument("--stretch-compliance", type=float, default=1.0e-9)
    parser.add_argument("--bend-compliance", type=float, default=1.0e-8)
    parser.add_argument("--contact-compliance", type=float, default=0.0)
    parser.add_argument("--stretch-damping-beta", type=float, default=0.0)
    parser.add_argument("--bend-damping-beta", type=float, default=0.0)
    parser.add_argument("--contact-damping-beta", type=float, default=0.0)
    parser.add_argument("--solid-density-scale", type=float, default=1.0)
    parser.add_argument("--grid-x", type=int, default=60)
    parser.add_argument("--grid-y", type=int, default=66)
    parser.add_argument("--grid-z", type=int, default=40)
    parser.add_argument("--max-particles-per-cell", type=int, default=256)
    parser.add_argument("--max-neighbors", type=int, default=1024)
    parser.add_argument("--max-pair-contacts", type=int, default=2097152)
    parser.add_argument("--show-window", action="store_true")
    parser.add_argument("--render-backend", choices=("genesis", "ggui"), default="genesis")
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
    if min(args.fluid_nx, args.fluid_ny, args.fluid_nz) < 1:
        raise ValueError("fluid lattice dimensions must be positive")
    for name in (
        "fluid_spacing",
        "fluid_radius",
        "fluid_mass",
        "kernel_radius",
        "box_spacing",
        "solid_radius",
        "solid_mass",
    ):
        if getattr(args, name) <= 0.0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    for name in (
        "density_compliance",
        "density_damping_beta",
        "artificial_pressure_k",
        "stretch_compliance",
        "bend_compliance",
        "contact_compliance",
        "stretch_damping_beta",
        "bend_damping_beta",
        "contact_damping_beta",
    ):
        if getattr(args, name) < 0.0:
            raise ValueError(f"--{name.replace('_', '-')} must be non-negative")
    if args.density_sor <= 0.0:
        raise ValueError("--density-sor must be positive")
    if args.artificial_pressure_delta_q <= 0.0:
        raise ValueError("--artificial-pressure-delta-q must be positive")
    if args.rest_density is not None and args.rest_density <= 0.0:
        raise ValueError("--rest-density must be positive")
    if args.solid_density_scale < 0.0:
        raise ValueError("--solid-density-scale must be non-negative")
    if args.solid_opacity < 0.0 or args.solid_opacity > 1.0:
        raise ValueError("--solid-opacity must be between 0 and 1")
    if args.max_particles_per_cell < 1:
        raise ValueError("--max-particles-per-cell must be positive")
    if args.max_neighbors < 1:
        raise ValueError("--max-neighbors must be positive")
    if args.max_pair_contacts < 1:
        raise ValueError("--max-pair-contacts must be positive")
    if args.keep_open and not args.show_window:
        raise ValueError("--keep-open requires --show-window")


def simulation_steps(args: argparse.Namespace) -> int:
    if args.duration is None:
        return args.steps
    return math.ceil(args.duration / args.dt)


def build_scene(args: argparse.Namespace) -> BuiltCupsScene:
    elastic_bounds = CupBounds(
        min_corner=(0.12, 0.06, 0.25),
        max_corner=(0.57, 0.51, 0.70),
    )
    rigid_bounds = CupBounds(
        min_corner=(0.88, 0.06, 0.25),
        max_corner=(1.33, 0.51, 0.70),
    )
    fluid_extent_x = args.fluid_spacing * float(args.fluid_nx - 1)
    fluid_extent_z = args.fluid_spacing * float(args.fluid_nz - 1)
    elastic_fluid_origin = (
        0.5 * (elastic_bounds.min_corner[0] + elastic_bounds.max_corner[0]) - 0.5 * fluid_extent_x,
        0.58,
        0.5 * (elastic_bounds.min_corner[2] + elastic_bounds.max_corner[2]) - 0.5 * fluid_extent_z,
    )
    rigid_fluid_origin = (
        0.5 * (rigid_bounds.min_corner[0] + rigid_bounds.max_corner[0]) - 0.5 * fluid_extent_x,
        0.58,
        0.5 * (rigid_bounds.min_corner[2] + rigid_bounds.max_corner[2]) - 0.5 * fluid_extent_z,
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
            grid_origin=(0.0, -0.10, 0.0),
        )
    )
    elastic_cup = scene.add_elastic_box(
        min_corner=elastic_bounds.min_corner,
        max_corner=elastic_bounds.max_corner,
        spacing=args.box_spacing,
        particle_mass=args.solid_mass,
        stretch_compliance=args.stretch_compliance,
        bend_compliance=args.bend_compliance,
        stretch_damping_beta=args.stretch_damping_beta,
        bend_damping_beta=args.bend_damping_beta,
        phase=SOLID_PHASE,
        fix_bottom=True,
        name="elastic_cup",
    )
    rigid_cup = scene.add_elastic_box(
        min_corner=rigid_bounds.min_corner,
        max_corner=rigid_bounds.max_corner,
        spacing=args.box_spacing,
        particle_mass=args.solid_mass,
        stretch_compliance=args.stretch_compliance,
        bend_compliance=args.bend_compliance,
        stretch_damping_beta=args.stretch_damping_beta,
        bend_damping_beta=args.bend_damping_beta,
        phase=SOLID_PHASE,
        fix_bottom=True,
        name="rigid_pinned_cup",
    )
    elastic_fluid = scene.add_fluid_block(
        shape=(args.fluid_nx, args.fluid_ny, args.fluid_nz),
        origin=elastic_fluid_origin,
        spacing=args.fluid_spacing,
        particle_mass=args.fluid_mass,
        particle_radius=args.fluid_radius,
        kernel_radius=args.kernel_radius,
        density_compliance=args.density_compliance,
        density_damping_beta=args.density_damping_beta,
        artificial_pressure_k=args.artificial_pressure_k,
        artificial_pressure_delta_q=args.artificial_pressure_delta_q,
        rest_density=args.rest_density,
        density_sor=args.density_sor,
        phase=FLUID_PHASE,
        name="fluid_above_elastic_cup",
    )
    rigid_fluid = scene.add_fluid_block(
        shape=(args.fluid_nx, args.fluid_ny, args.fluid_nz),
        origin=rigid_fluid_origin,
        spacing=args.fluid_spacing,
        particle_mass=args.fluid_mass,
        particle_radius=args.fluid_radius,
        kernel_radius=args.kernel_radius,
        density_compliance=args.density_compliance,
        density_damping_beta=args.density_damping_beta,
        artificial_pressure_k=args.artificial_pressure_k,
        artificial_pressure_delta_q=args.artificial_pressure_delta_q,
        rest_density=args.rest_density,
        density_sor=args.density_sor,
        phase=FLUID_PHASE,
        name="fluid_above_rigid_cup",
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
        damping_beta=args.contact_damping_beta,
    )
    scene.add_static_box_collider(
        min_corner=(0.0, 0.0, 0.0),
        max_corner=(1.45, 1.40, 1.0),
        particle_radius=args.fluid_radius,
        compliance=0.0,
        damping_beta=args.contact_damping_beta,
        name="wide_safety_bounds",
    )
    scene.build()

    if (
        scene.state is None
        or scene.simulation is None
        or elastic_cup.range is None
        or rigid_cup.range is None
        or elastic_fluid.range is None
        or rigid_fluid.range is None
    ):
        raise RuntimeError("fluid-into-cups scene did not build")

    positions = scene.state.x.to_numpy()[: scene.particle_count()]
    initial_elastic = positions[elastic_cup.range.start : elastic_cup.range.stop].copy()
    initial_rigid = positions[rigid_cup.range.start : rigid_cup.range.stop].copy()
    rigid_pin = PinnedParticleRange(scene.state, rigid_cup.range, initial_rigid)
    rest_density = scene.simulation.fluid_params.rest_density if scene.simulation.fluid_params else 0.0

    return BuiltCupsScene(
        scene=scene,
        elastic_cup_range=elastic_cup.range,
        rigid_cup_range=rigid_cup.range,
        elastic_fluid_range=elastic_fluid.range,
        rigid_fluid_range=rigid_fluid.range,
        elastic_cup_bounds=elastic_bounds,
        rigid_cup_bounds=rigid_bounds,
        initial_elastic_cup=initial_elastic,
        initial_rigid_cup=initial_rigid,
        rigid_pin=rigid_pin,
        rest_density=rest_density,
    )


def make_render_buffers(
    built: BuiltCupsScene,
) -> tuple[
    ParticleRangeRenderBuffer,
    ParticleRangeRenderBuffer,
    ParticleRangeRenderBuffer,
    ParticleRangeRenderBuffer,
]:
    if built.scene.state is None:
        raise RuntimeError("scene has no state")
    return (
        ParticleRangeRenderBuffer(built.elastic_cup_range.count, built.scene.state),
        ParticleRangeRenderBuffer(built.rigid_cup_range.count, built.scene.state),
        ParticleRangeRenderBuffer(built.elastic_fluid_range.count, built.scene.state),
        ParticleRangeRenderBuffer(built.rigid_fluid_range.count, built.scene.state),
    )


def draw_scene(
    renderer: GGUIParticleRenderer,
    built: BuiltCupsScene,
    elastic_cup_buffer: ParticleRangeRenderBuffer,
    rigid_cup_buffer: ParticleRangeRenderBuffer,
    elastic_fluid_buffer: ParticleRangeRenderBuffer,
    rigid_fluid_buffer: ParticleRangeRenderBuffer,
    args: argparse.Namespace,
) -> None:
    elastic_cup_buffer.copy_from(built.elastic_cup_range.start, built.elastic_cup_range.count)
    rigid_cup_buffer.copy_from(built.rigid_cup_range.start, built.rigid_cup_range.count)
    elastic_fluid_buffer.copy_from(
        built.elastic_fluid_range.start,
        built.elastic_fluid_range.count,
    )
    rigid_fluid_buffer.copy_from(built.rigid_fluid_range.start, built.rigid_fluid_range.count)

    renderer.begin_frame()
    renderer.draw_particle_field(
        elastic_fluid_buffer.centers,
        built.elastic_fluid_range.count,
        radius=args.fluid_radius,
        color=(0.10, 0.48, 1.0),
    )
    renderer.draw_particle_field(
        rigid_fluid_buffer.centers,
        built.rigid_fluid_range.count,
        radius=args.fluid_radius,
        color=(0.05, 0.72, 1.0),
    )
    renderer.draw_particle_field(
        elastic_cup_buffer.centers,
        built.elastic_cup_range.count,
        radius=args.solid_radius * 0.55,
        color=(0.95, 0.58, 0.20),
        opacity=args.solid_opacity,
    )
    renderer.draw_particle_field(
        rigid_cup_buffer.centers,
        built.rigid_cup_range.count,
        radius=args.solid_radius * 0.55,
        color=(0.58, 0.62, 0.68),
        opacity=args.solid_opacity,
    )
    renderer.end_frame()
    renderer.show()


def run_windowed_simulation(
    renderer: GGUIParticleRenderer,
    args: argparse.Namespace,
    steps: int,
) -> BuiltCupsScene:
    built = build_scene(args)
    (
        elastic_cup_buffer,
        rigid_cup_buffer,
        elastic_fluid_buffer,
        rigid_fluid_buffer,
    ) = make_render_buffers(built)

    def reset() -> None:
        nonlocal built, elastic_cup_buffer, rigid_cup_buffer, elastic_fluid_buffer, rigid_fluid_buffer
        built = build_scene(args)
        (
            elastic_cup_buffer,
            rigid_cup_buffer,
            elastic_fluid_buffer,
            rigid_fluid_buffer,
        ) = make_render_buffers(built)

    def step() -> None:
        built.scene.step()

    def draw() -> None:
        draw_scene(
            renderer,
            built,
            elastic_cup_buffer,
            rigid_cup_buffer,
            elastic_fluid_buffer,
            rigid_fluid_buffer,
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


def run_headless_simulation(args: argparse.Namespace, steps: int) -> BuiltCupsScene:
    built = build_scene(args)
    for _ in range(steps):
        built.scene.step()
    return built


def count_particles_in_bounds(
    positions: np.ndarray,
    bounds: CupBounds,
    radius: float,
) -> int:
    lower = np.asarray(bounds.min_corner, dtype=np.float32) - radius
    upper = np.asarray(bounds.max_corner, dtype=np.float32) + radius
    mask = (
        (positions[:, 0] >= lower[0])
        & (positions[:, 0] <= upper[0])
        & (positions[:, 1] >= lower[1])
        & (positions[:, 1] <= upper[1])
        & (positions[:, 2] >= lower[2])
        & (positions[:, 2] <= upper[2])
    )
    return int(mask.sum())


def max_displacement(current: np.ndarray, initial: np.ndarray) -> float:
    delta = current - initial
    return float(np.sqrt((delta * delta).sum(axis=1)).max())


def print_stats(built: BuiltCupsScene, args: argparse.Namespace, steps: int) -> None:
    scene = built.scene
    state = scene.state
    if state is None:
        raise RuntimeError("scene has no state")

    positions = state.x.to_numpy()[: state.count()]
    elastic_cup_positions = positions[built.elastic_cup_range.start : built.elastic_cup_range.stop]
    rigid_cup_positions = positions[built.rigid_cup_range.start : built.rigid_cup_range.stop]
    elastic_fluid_positions = positions[
        built.elastic_fluid_range.start : built.elastic_fluid_range.stop
    ]
    rigid_fluid_positions = positions[built.rigid_fluid_range.start : built.rigid_fluid_range.stop]
    density_stats = scene.density_error_stats()
    static_contact_stats = scene.contact_stats()
    pair_contact_stats = scene.particle_pair_contact_stats()
    spatial_stats = scene.spatial_hash_stats()
    particle_volume = 4.0 * math.pi * args.fluid_radius**3 / 3.0

    elastic_fluid_in_cup = count_particles_in_bounds(
        elastic_fluid_positions,
        built.elastic_cup_bounds,
        args.fluid_radius,
    )
    rigid_fluid_in_cup = count_particles_in_bounds(
        rigid_fluid_positions,
        built.rigid_cup_bounds,
        args.fluid_radius,
    )
    elastic_cup_displacement = max_displacement(elastic_cup_positions, built.initial_elastic_cup)
    rigid_cup_displacement = max_displacement(rigid_cup_positions, built.initial_rigid_cup)

    print("example fluid_into_elastic_rigid_cups_3d")
    print("backend cuda")
    print(f"particles {state.count()}")
    print(f"elastic_cup_particles {built.elastic_cup_range.count}")
    print(f"rigid_cup_particles {built.rigid_cup_range.count}")
    print(f"elastic_fluid_particles {built.elastic_fluid_range.count}")
    print(f"rigid_fluid_particles {built.rigid_fluid_range.count}")
    print(f"distance_constraints {scene.distance_constraint_count()}")
    print(f"steps {steps}")
    print(f"simulated_seconds {steps * args.dt:.6f}")
    print(f"iterations {args.iterations}")
    print(f"substeps {args.substeps}")
    print(f"fluid_radius {args.fluid_radius:.6f}")
    print(f"fluid_spacing {args.fluid_spacing:.6f}")
    print(f"solid_radius {args.solid_radius:.6f}")
    print(f"box_spacing {args.box_spacing:.6f}")
    print(f"stretch_compliance {args.stretch_compliance:.6e}")
    print(f"bend_compliance {args.bend_compliance:.6e}")
    print(f"contact_compliance {args.contact_compliance:.6e}")
    print(f"stretch_damping_beta {args.stretch_damping_beta:.6e}")
    print(f"bend_damping_beta {args.bend_damping_beta:.6e}")
    print(f"contact_damping_beta {args.contact_damping_beta:.6e}")
    print(f"density_sor {args.density_sor:.6e}")
    print(f"density_damping_beta {args.density_damping_beta:.6e}")
    print(f"artificial_pressure_k {args.artificial_pressure_k:.6e}")
    print(f"artificial_pressure_delta_q {args.artificial_pressure_delta_q:.6e}")
    print(f"solid_density_scale {args.solid_density_scale:.6e}")
    print(f"rest_density {built.rest_density:.6f}")
    print(f"avg_density_error {density_stats['avg_density_error']:.6e}")
    print(f"max_density_error {density_stats['max_density_error']:.6e}")
    print(f"elastic_fluid_in_cup_particles {elastic_fluid_in_cup}")
    print(f"rigid_fluid_in_cup_particles {rigid_fluid_in_cup}")
    print(f"fluid_particle_volume {particle_volume:.9e}")
    print(f"elastic_fluid_total_particle_volume {particle_volume * built.elastic_fluid_range.count:.9e}")
    print(f"rigid_fluid_total_particle_volume {particle_volume * built.rigid_fluid_range.count:.9e}")
    print(f"elastic_fluid_min_y {float(elastic_fluid_positions[:, 1].min()):.6f}")
    print(f"elastic_fluid_max_y {float(elastic_fluid_positions[:, 1].max()):.6f}")
    print(f"rigid_fluid_min_y {float(rigid_fluid_positions[:, 1].min()):.6f}")
    print(f"rigid_fluid_max_y {float(rigid_fluid_positions[:, 1].max()):.6f}")
    print(f"elastic_cup_max_displacement {elastic_cup_displacement:.6e}")
    print(f"rigid_cup_max_displacement {rigid_cup_displacement:.6e}")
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
        renderer_cls = GenesisStyleParticleRenderer if args.render_backend == "genesis" else GGUIParticleRenderer
        renderer = renderer_cls(
            ParticleRenderConfig(
                title="XPBD Fluid Into Elastic and Rigid Cups",
                camera_position=(1.75, 1.20, 1.45),
                camera_lookat=(0.72, 0.42, 0.48),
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
