"""Run a 3D fluid block falling into a generic elastic open box."""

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


FLUID_PHASE = 1
ELASTIC_PHASE = 2


@dataclass
class BuiltFluidElasticScene:
    scene: Scene
    elastic_range: ParticleRange
    fluid_range: ParticleRange
    initial_elastic: np.ndarray
    rest_density: float
    elastic_min: tuple[float, float, float]
    elastic_max: tuple[float, float, float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--dt", type=float, default=1.0 / 120.0)
    parser.add_argument("--substeps", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--gravity-y", type=float, default=-9.81)
    parser.add_argument("--fluid-nx", type=int, default=4)
    parser.add_argument("--fluid-ny", type=int, default=4)
    parser.add_argument("--fluid-nz", type=int, default=4)
    parser.add_argument("--fluid-spacing", type=float, default=0.075)
    parser.add_argument("--fluid-radius", type=float, default=0.04)
    parser.add_argument("--fluid-mass", type=float, default=1.0)
    parser.add_argument("--kernel-radius", type=float, default=0.15)
    parser.add_argument("--density-compliance", type=float, default=1.0e-4)
    parser.add_argument("--density-damping-beta", type=float, default=0.0)
    parser.add_argument("--artificial-pressure-k", type=float, default=1.0e-5)
    parser.add_argument("--artificial-pressure-delta-q", type=float, default=0.1)
    parser.add_argument("--density-sor", type=float, default=1.0)
    parser.add_argument("--rest-density", type=float, default=None)
    parser.add_argument("--box-spacing", type=float, default=0.08333333333333333)
    parser.add_argument("--solid-radius", type=float, default=0.055)
    parser.add_argument("--solid-opacity", type=float, default=0.5)
    parser.add_argument("--solid-mass", type=float, default=2.0)
    parser.add_argument("--stretch-compliance", type=float, default=1.0e-8)
    parser.add_argument("--bend-compliance", type=float, default=1.0e-7)
    parser.add_argument("--contact-compliance", type=float, default=0.0)
    parser.add_argument("--stretch-damping-beta", type=float, default=0.0)
    parser.add_argument("--bend-damping-beta", type=float, default=0.0)
    parser.add_argument("--contact-damping-beta", type=float, default=0.0)
    parser.add_argument("--solid-density-scale", type=float, default=1.0)
    parser.add_argument("--grid-x", type=int, default=12)
    parser.add_argument("--grid-y", type=int, default=16)
    parser.add_argument("--grid-z", type=int, default=12)
    parser.add_argument("--max-particles-per-cell", type=int, default=64)
    parser.add_argument("--max-neighbors", type=int, default=192)
    parser.add_argument("--max-pair-contacts", type=int, default=65536)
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


def build_fluid_elastic_scene(args: argparse.Namespace) -> BuiltFluidElasticScene:
    elastic_min = (0.25, 0.05, 0.25)
    elastic_max = (0.75, 0.45, 0.75)
    fluid_origin = (0.36, 0.52, 0.36)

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
        )
    )
    elastic = scene.add_elastic_box(
        min_corner=elastic_min,
        max_corner=elastic_max,
        spacing=args.box_spacing,
        particle_mass=args.solid_mass,
        stretch_compliance=args.stretch_compliance,
        bend_compliance=args.bend_compliance,
        stretch_damping_beta=args.stretch_damping_beta,
        bend_damping_beta=args.bend_damping_beta,
        phase=ELASTIC_PHASE,
        fix_bottom=True,
        name="elastic_open_box",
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
        name="falling_fluid_block",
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
        max_corner=(1.0, 1.6, 1.0),
        particle_radius=args.fluid_radius,
        compliance=0.0,
        damping_beta=args.contact_damping_beta,
        name="wide_safety_bounds",
    )
    scene.build()

    if scene.state is None or scene.simulation is None or elastic.range is None or fluid.range is None:
        raise RuntimeError("fluid-elastic scene did not build")

    initial_positions = scene.state.x.to_numpy()[: scene.particle_count()]
    initial_elastic = initial_positions[elastic.range.start : elastic.range.stop].copy()
    rest_density = scene.simulation.fluid_params.rest_density if scene.simulation.fluid_params else 0.0
    return BuiltFluidElasticScene(
        scene=scene,
        elastic_range=elastic.range,
        fluid_range=fluid.range,
        initial_elastic=initial_elastic,
        rest_density=rest_density,
        elastic_min=elastic_min,
        elastic_max=elastic_max,
    )


def draw_scene(
    renderer: GGUIParticleRenderer,
    built: BuiltFluidElasticScene,
    elastic_buffer: ParticleRangeRenderBuffer,
    fluid_buffer: ParticleRangeRenderBuffer,
    args: argparse.Namespace,
) -> None:
    state = built.scene.state
    if state is None:
        raise RuntimeError("scene has no state")
    elastic_range = built.elastic_range
    fluid_range = built.fluid_range
    elastic_buffer.copy_from(elastic_range.start, elastic_range.count)
    fluid_buffer.copy_from(fluid_range.start, fluid_range.count)

    renderer.begin_frame()
    renderer.draw_particle_field(
        elastic_buffer.centers,
        elastic_range.count,
        radius=args.solid_radius * 0.55,
        color=(0.92, 0.64, 0.22),
        opacity=args.solid_opacity,
    )
    renderer.draw_particle_field(
        fluid_buffer.centers,
        fluid_range.count,
        radius=args.fluid_radius,
        color=(0.16, 0.52, 1.0),
    )
    renderer.end_frame()
    renderer.show()


def make_render_buffers(
    built: BuiltFluidElasticScene,
) -> tuple[ParticleRangeRenderBuffer, ParticleRangeRenderBuffer]:
    if built.scene.state is None:
        raise RuntimeError("scene has no state")
    return (
        ParticleRangeRenderBuffer(built.elastic_range.count, built.scene.state),
        ParticleRangeRenderBuffer(built.fluid_range.count, built.scene.state),
    )


def run_windowed_simulation(
    renderer: GGUIParticleRenderer,
    args: argparse.Namespace,
    steps: int,
) -> BuiltFluidElasticScene:
    built = build_fluid_elastic_scene(args)
    elastic_buffer, fluid_buffer = make_render_buffers(built)

    def reset() -> None:
        nonlocal built, elastic_buffer, fluid_buffer
        built = build_fluid_elastic_scene(args)
        elastic_buffer, fluid_buffer = make_render_buffers(built)

    def step() -> None:
        built.scene.step()

    def draw() -> None:
        draw_scene(renderer, built, elastic_buffer, fluid_buffer, args)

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
                title="XPBD Fluid Into Elastic Box",
                camera_position=(1.45, 1.15, 1.45),
                camera_lookat=(0.5, 0.42, 0.5),
                particle_radius=args.fluid_radius,
            ),
            show_window=True,
        )
        try:
            built = run_windowed_simulation(renderer, args, steps)
        finally:
            renderer.destroy()
    else:
        built = build_fluid_elastic_scene(args)
        for _ in range(steps):
            built.scene.step()

    scene = built.scene
    state = scene.state
    if state is None:
        raise RuntimeError("scene has no state")
    positions = state.x.to_numpy()[: state.count()]
    fluid_positions = positions[built.fluid_range.start : built.fluid_range.stop]
    elastic_positions = positions[built.elastic_range.start : built.elastic_range.stop]
    elastic_delta = elastic_positions - built.initial_elastic
    elastic_displacement = np.sqrt((elastic_delta * elastic_delta).sum(axis=1))
    mobile_mask = built.initial_elastic[:, 1] > built.elastic_min[1] + 1.0e-6

    inside_box = (
        (fluid_positions[:, 0] >= built.elastic_min[0] - args.fluid_radius)
        & (fluid_positions[:, 0] <= built.elastic_max[0] + args.fluid_radius)
        & (fluid_positions[:, 1] >= built.elastic_min[1])
        & (fluid_positions[:, 1] <= built.elastic_max[1] + args.fluid_radius)
        & (fluid_positions[:, 2] >= built.elastic_min[2] - args.fluid_radius)
        & (fluid_positions[:, 2] <= built.elastic_max[2] + args.fluid_radius)
    )

    density_stats = scene.density_error_stats()
    static_contact_stats = scene.contact_stats()
    pair_contact_stats = scene.particle_pair_contact_stats()
    spatial_stats = scene.spatial_hash_stats()
    mobile_max_displacement = (
        float(elastic_displacement[mobile_mask].max()) if np.any(mobile_mask) else 0.0
    )

    print("example fluid_elastic_box_3d")
    print("backend cuda")
    print(f"particles {state.count()}")
    print(f"fluid_particles {built.fluid_range.count}")
    print(f"elastic_particles {built.elastic_range.count}")
    print(f"distance_constraints {scene.distance_constraint_count()}")
    print(f"steps {steps}")
    print(f"simulated_seconds {steps * args.dt:.6f}")
    print(f"iterations {args.iterations}")
    print(f"substeps {args.substeps}")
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
    print(f"fluid_min_y {float(fluid_positions[:, 1].min()):.6f}")
    print(f"fluid_max_y {float(fluid_positions[:, 1].max()):.6f}")
    print(f"fluid_in_box_particles {int(inside_box.sum())}")
    print(f"elastic_min_y {float(elastic_positions[:, 1].min()):.6f}")
    print(f"elastic_max_y {float(elastic_positions[:, 1].max()):.6f}")
    print(f"elastic_max_displacement {float(elastic_displacement.max()):.6e}")
    print(f"elastic_mobile_max_displacement {mobile_max_displacement:.6e}")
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


if __name__ == "__main__":
    main()
