"""Run a first 3D XPBD pouring scene with two generic elastic containers."""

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
from xpbd.scene import ParticleRange, Scene, SceneConfig


FLUID_PHASE = 1
ELASTIC_PHASE = 2


@dataclass(frozen=True)
class ContainerBounds:
    min_corner: tuple[float, float, float]
    max_corner: tuple[float, float, float]


@ti.data_oriented
class KinematicRangeTiltDriver:
    """Example-level keyframe tilt driver for a contiguous particle range.

    The source container is represented as ordinary particles in the generic
    state. This driver only pins and transforms one particle range for the
    pouring example; it is not a new solver feature.
    """

    def __init__(
        self,
        state: SimulationState,
        particle_range: ParticleRange,
        rest_positions: np.ndarray,
        pivot: tuple[float, float, float],
        start_time: float,
        duration: float,
        max_angle_degrees: float,
    ):
        self.state = state
        self.start = int(particle_range.start)
        self.count = int(particle_range.count)
        self.pivot = tuple(float(v) for v in pivot)
        self.start_time = float(start_time)
        self.duration = max(float(duration), 1.0e-6)
        self.max_angle = math.radians(float(max_angle_degrees))
        self.rest_positions = ti.Vector.field(3, dtype=ti.f32, shape=self.count)
        self.rest_positions.from_numpy(np.asarray(rest_positions, dtype=np.float32))
        self.pin_particles()
        self.apply(0.0)

    @ti.kernel
    def pin_particles(self):
        zero = ti.Vector([0.0, 0.0, 0.0])
        for local_i in range(self.count):
            i = self.start + local_i
            self.state.inv_mass[i] = 0.0
            self.state.v[i] = zero

    def apply(self, time_seconds: float) -> None:
        u = (float(time_seconds) - self.start_time) / self.duration
        u = min(1.0, max(0.0, u))
        smooth_u = u * u * (3.0 - 2.0 * u)
        angle = -self.max_angle * smooth_u
        self._apply_transform(
            math.cos(angle),
            math.sin(angle),
            self.pivot[0],
            self.pivot[1],
            self.pivot[2],
        )

    @ti.kernel
    def _apply_transform(
        self,
        cos_angle: ti.f32,
        sin_angle: ti.f32,
        pivot_x: ti.f32,
        pivot_y: ti.f32,
        pivot_z: ti.f32,
    ):
        pivot = ti.Vector([pivot_x, pivot_y, pivot_z])
        zero = ti.Vector([0.0, 0.0, 0.0])
        for local_i in range(self.count):
            i = self.start + local_i
            rel = self.rest_positions[local_i] - pivot
            p = ti.Vector(
                [
                    cos_angle * rel[0] - sin_angle * rel[1],
                    sin_angle * rel[0] + cos_angle * rel[1],
                    rel[2],
                ]
            ) + pivot
            self.state.x[i] = p
            self.state.x_prev[i] = p
            self.state.v[i] = zero


if __import__("os").environ.get("XPBD_BACKEND", "").lower() == "warp":
    from warp_xpbd.scene.controllers import KinematicRangeTiltDriver


@dataclass
class BuiltPouringScene:
    scene: Scene
    source_range: ParticleRange
    target_range: ParticleRange
    fluid_range: ParticleRange
    source_bounds: ContainerBounds
    target_bounds: ContainerBounds
    source_driver: KinematicRangeTiltDriver
    rest_density: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=360)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--dt", type=float, default=1.0 / 120.0)
    parser.add_argument("--substeps", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--gravity-y", type=float, default=-9.81)
    parser.add_argument("--fluid-nx", type=int, default=4)
    parser.add_argument("--fluid-ny", type=int, default=4)
    parser.add_argument("--fluid-nz", type=int, default=4)
    parser.add_argument("--fluid-spacing", type=float, default=0.055)
    parser.add_argument("--fluid-radius", type=float, default=0.03)
    parser.add_argument("--fluid-mass", type=float, default=0.35)
    parser.add_argument("--kernel-radius", type=float, default=0.11)
    parser.add_argument("--density-compliance", type=float, default=1.0e-4)
    parser.add_argument("--density-damping-beta", type=float, default=0.0)
    parser.add_argument("--artificial-pressure-k", type=float, default=1.0e-5)
    parser.add_argument("--artificial-pressure-delta-q", type=float, default=0.1)
    parser.add_argument("--density-sor", "--density-relaxation", dest="density_sor", type=float, default=0.2)
    parser.add_argument("--rest-density", type=float, default=None)
    parser.add_argument("--box-spacing", type=float, default=0.075)
    parser.add_argument("--solid-radius", type=float, default=0.044)
    parser.add_argument("--solid-opacity", type=float, default=0.5)
    parser.add_argument("--solid-mass", type=float, default=1.0)
    parser.add_argument("--stretch-compliance", type=float, default=1.0e-8)
    parser.add_argument("--bend-compliance", type=float, default=1.0e-7)
    parser.add_argument("--contact-compliance", type=float, default=0.0)
    parser.add_argument("--stretch-damping-beta", type=float, default=0.0)
    parser.add_argument("--bend-damping-beta", type=float, default=0.0)
    parser.add_argument("--contact-damping-beta", type=float, default=0.0)
    parser.add_argument("--solid-density-scale", type=float, default=1.0)
    parser.add_argument("--tilt-start", type=float, default=0.35)
    parser.add_argument("--tilt-duration", type=float, default=1.35)
    parser.add_argument("--tilt-angle", type=float, default=128.0)
    parser.add_argument("--grid-x", type=int, default=16)
    parser.add_argument("--grid-y", type=int, default=22)
    parser.add_argument("--grid-z", type=int, default=12)
    parser.add_argument("--max-particles-per-cell", type=int, default=256)
    parser.add_argument("--max-neighbors", type=int, default=256)
    parser.add_argument("--max-pair-contacts", type=int, default=131072)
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
        "tilt_duration",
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


def build_pouring_scene(args: argparse.Namespace) -> BuiltPouringScene:
    source_bounds = ContainerBounds(
        min_corner=(0.10, 0.80, 0.25),
        max_corner=(0.55, 1.25, 0.70),
    )
    target_bounds = ContainerBounds(
        min_corner=(0.68, 0.06, 0.25),
        max_corner=(1.13, 0.51, 0.70),
    )
    fluid_origin = (0.24, 0.90, 0.38)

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
            grid_origin=(0.0, -0.25, 0.0),
        )
    )

    source = scene.add_elastic_box(
        min_corner=source_bounds.min_corner,
        max_corner=source_bounds.max_corner,
        spacing=args.box_spacing,
        particle_mass=args.solid_mass,
        stretch_compliance=args.stretch_compliance,
        bend_compliance=args.bend_compliance,
        stretch_damping_beta=args.stretch_damping_beta,
        bend_damping_beta=args.bend_damping_beta,
        phase=ELASTIC_PHASE,
        fix_bottom=True,
        name="source_elastic_container",
    )
    target = scene.add_elastic_box(
        min_corner=target_bounds.min_corner,
        max_corner=target_bounds.max_corner,
        spacing=args.box_spacing,
        particle_mass=args.solid_mass,
        stretch_compliance=args.stretch_compliance,
        bend_compliance=args.bend_compliance,
        stretch_damping_beta=args.stretch_damping_beta,
        bend_damping_beta=args.bend_damping_beta,
        phase=ELASTIC_PHASE,
        fix_bottom=True,
        name="target_elastic_container",
    )
    fluid = scene.add_fluid_block(
        shape=(args.fluid_nx, args.fluid_ny, args.fluid_nz),
        origin=fluid_origin,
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
        name="source_fluid_block",
    )
    scene.add_fluid_density_support(
        phase=ELASTIC_PHASE,
        particle_mass=args.solid_mass,
        sampling_scale=args.solid_density_scale,
    )
    scene.add_particle_pair_contact(
        phase_a=FLUID_PHASE,
        phase_b=ELASTIC_PHASE,
        radius_a=args.fluid_radius,
        radius_b=args.solid_radius,
        compliance=args.contact_compliance,
        damping_beta=args.contact_damping_beta,
    )
    scene.add_static_box_collider(
        min_corner=(0.0, 0.0, 0.0),
        max_corner=(1.35, 1.75, 1.0),
        particle_radius=args.fluid_radius,
        compliance=0.0,
        damping_beta=args.contact_damping_beta,
        name="wide_safety_bounds",
    )
    scene.build()

    if (
        scene.state is None
        or scene.simulation is None
        or source.range is None
        or target.range is None
        or fluid.range is None
    ):
        raise RuntimeError("pouring scene did not build")

    positions = scene.state.x.to_numpy()[: scene.particle_count()]
    source_rest = positions[source.range.start : source.range.stop].copy()
    pivot = (
        source_bounds.max_corner[0],
        source_bounds.min_corner[1],
        0.5 * (source_bounds.min_corner[2] + source_bounds.max_corner[2]),
    )
    source_driver = KinematicRangeTiltDriver(
        scene.state,
        source.range,
        source_rest,
        pivot,
        args.tilt_start,
        args.tilt_duration,
        args.tilt_angle,
    )
    rest_density = scene.simulation.fluid_params.rest_density if scene.simulation.fluid_params else 0.0

    return BuiltPouringScene(
        scene=scene,
        source_range=source.range,
        target_range=target.range,
        fluid_range=fluid.range,
        source_bounds=source_bounds,
        target_bounds=target_bounds,
        source_driver=source_driver,
        rest_density=rest_density,
    )


def draw_scene(
    renderer: GGUIParticleRenderer,
    built: BuiltPouringScene,
    source_buffer: ParticleRangeRenderBuffer,
    target_buffer: ParticleRangeRenderBuffer,
    fluid_buffer: ParticleRangeRenderBuffer,
    args: argparse.Namespace,
) -> None:
    source_buffer.copy_from(built.source_range.start, built.source_range.count)
    target_buffer.copy_from(built.target_range.start, built.target_range.count)
    fluid_buffer.copy_from(built.fluid_range.start, built.fluid_range.count)

    renderer.begin_frame()
    renderer.draw_particle_field(
        source_buffer.centers,
        built.source_range.count,
        radius=args.solid_radius * 0.55,
        color=(0.95, 0.55, 0.18),
        opacity=args.solid_opacity,
    )
    renderer.draw_particle_field(
        target_buffer.centers,
        built.target_range.count,
        radius=args.solid_radius * 0.55,
        color=(0.78, 0.68, 0.40),
        opacity=args.solid_opacity,
    )
    renderer.draw_particle_field(
        fluid_buffer.centers,
        built.fluid_range.count,
        radius=args.fluid_radius,
        color=(0.12, 0.50, 1.0),
    )
    renderer.end_frame()
    renderer.show()


def make_render_buffers(
    built: BuiltPouringScene,
) -> tuple[ParticleRangeRenderBuffer, ParticleRangeRenderBuffer, ParticleRangeRenderBuffer]:
    if built.scene.state is None:
        raise RuntimeError("scene has no state")
    return (
        ParticleRangeRenderBuffer(built.source_range.count, built.scene.state),
        ParticleRangeRenderBuffer(built.target_range.count, built.scene.state),
        ParticleRangeRenderBuffer(built.fluid_range.count, built.scene.state),
    )


def run_windowed_simulation(
    renderer: GGUIParticleRenderer,
    args: argparse.Namespace,
    steps: int,
) -> BuiltPouringScene:
    built = build_pouring_scene(args)
    source_buffer, target_buffer, fluid_buffer = make_render_buffers(built)

    def reset() -> None:
        nonlocal built, source_buffer, target_buffer, fluid_buffer
        built = build_pouring_scene(args)
        source_buffer, target_buffer, fluid_buffer = make_render_buffers(built)

    def step() -> None:
        if built.scene.simulation is None:
            raise RuntimeError("scene has no simulation")
        built.source_driver.apply(built.scene.simulation.time_seconds)
        built.scene.step()

    def draw() -> None:
        draw_scene(renderer, built, source_buffer, target_buffer, fluid_buffer, args)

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


def run_headless_simulation(args: argparse.Namespace, steps: int) -> BuiltPouringScene:
    built = build_pouring_scene(args)
    for _ in range(steps):
        if built.scene.simulation is None:
            raise RuntimeError("scene has no simulation")
        built.source_driver.apply(built.scene.simulation.time_seconds)
        built.scene.step()
    return built


def count_particles_in_bounds(
    positions: np.ndarray,
    bounds: ContainerBounds,
    radius: float,
) -> np.ndarray:
    lower = np.asarray(bounds.min_corner, dtype=np.float32) - radius
    upper = np.asarray(bounds.max_corner, dtype=np.float32) + radius
    return (
        (positions[:, 0] >= lower[0])
        & (positions[:, 0] <= upper[0])
        & (positions[:, 1] >= lower[1])
        & (positions[:, 1] <= upper[1])
        & (positions[:, 2] >= lower[2])
        & (positions[:, 2] <= upper[2])
    )


def print_stats(built: BuiltPouringScene, args: argparse.Namespace, steps: int) -> None:
    scene = built.scene
    state = scene.state
    if state is None:
        raise RuntimeError("scene has no state")

    positions = state.x.to_numpy()[: state.count()]
    source_positions = positions[built.source_range.start : built.source_range.stop]
    target_positions = positions[built.target_range.start : built.target_range.stop]
    fluid_positions = positions[built.fluid_range.start : built.fluid_range.stop]
    source_mask = count_particles_in_bounds(fluid_positions, built.source_bounds, args.fluid_radius)
    target_mask = count_particles_in_bounds(fluid_positions, built.target_bounds, args.fluid_radius)
    outside_mask = ~(source_mask | target_mask)
    density_stats = scene.density_error_stats()
    static_contact_stats = scene.contact_stats()
    pair_contact_stats = scene.particle_pair_contact_stats()
    spatial_stats = scene.spatial_hash_stats()
    particle_volume = 4.0 * math.pi * args.fluid_radius**3 / 3.0

    print("example pouring_cups_3d")
    print("backend cuda")
    print(f"particles {state.count()}")
    print(f"source_particles {built.source_range.count}")
    print(f"target_particles {built.target_range.count}")
    print(f"fluid_particles {built.fluid_range.count}")
    print(f"distance_constraints {scene.distance_constraint_count()}")
    print(f"steps {steps}")
    print(f"simulated_seconds {steps * args.dt:.6f}")
    print(f"iterations {args.iterations}")
    print(f"substeps {args.substeps}")
    print(f"tilt_start {args.tilt_start:.6f}")
    print(f"tilt_duration {args.tilt_duration:.6f}")
    print(f"tilt_angle {args.tilt_angle:.6f}")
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
    print(f"avg_density_violation {density_stats['avg_density_violation']:.6e}")
    print(f"max_density_violation {density_stats['max_density_violation']:.6e}")
    print(f"source_region_fluid_particles {int(source_mask.sum())}")
    print(f"target_region_fluid_particles {int(target_mask.sum())}")
    print(f"outside_region_fluid_particles {int(outside_mask.sum())}")
    print(f"fluid_particle_volume {particle_volume:.9e}")
    print(f"fluid_total_particle_volume {particle_volume * built.fluid_range.count:.9e}")
    print(f"fluid_min_y {float(fluid_positions[:, 1].min()):.6f}")
    print(f"fluid_max_y {float(fluid_positions[:, 1].max()):.6f}")
    print(f"fluid_min_x {float(fluid_positions[:, 0].min()):.6f}")
    print(f"fluid_max_x {float(fluid_positions[:, 0].max()):.6f}")
    print(f"source_min_y {float(source_positions[:, 1].min()):.6f}")
    print(f"source_max_y {float(source_positions[:, 1].max()):.6f}")
    print(f"target_min_y {float(target_positions[:, 1].min()):.6f}")
    print(f"target_max_y {float(target_positions[:, 1].max()):.6f}")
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
                title="XPBD Pouring Cups",
                camera_position=(1.85, 1.60, 1.50),
                camera_lookat=(0.62, 0.72, 0.48),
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
