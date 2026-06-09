"""Run water inside cup.glb converted to a tetrahedral XPBD shell."""

from __future__ import annotations

import argparse
import math
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh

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
ASSET_CUP_PHASE = 2
DEFAULT_CUP_PATH = PROJECT_ROOT / "src" / "examples" / "assets" / "cup.glb"


@dataclass
class BuiltAssetTetrahedralShellCupWaterScene:
    scene: Scene
    cup_range: ParticleRange
    fluid_range: ParticleRange
    initial_cup: np.ndarray
    cup_bounds: np.ndarray
    cup_bottom_y: float
    rest_density: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-path", type=Path, default=DEFAULT_CUP_PATH)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--dt", type=float, default=1.0 / 120.0)
    parser.add_argument("--substeps", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=28)
    parser.add_argument("--gravity-y", type=float, default=-9.81)
    parser.add_argument("--cup-center-x", type=float, default=0.50)
    parser.add_argument("--cup-bottom-y", type=float, default=0.08)
    parser.add_argument("--cup-center-z", type=float, default=0.50)
    parser.add_argument("--asset-scale", type=float, default=0.1)
    parser.add_argument("--voxel-pitch", type=float, default=0.01 )
    parser.add_argument("--cup-density", type=float, default=950.0)
    parser.add_argument("--youngs-modulus", type=float, default=1.0e7)
    parser.add_argument("--poisson-ratio", type=float, default=0.32)
    parser.add_argument("--cup-damping-beta", type=float, default=0.06)
    parser.add_argument("--fluid-nx", type=int, default=10)
    parser.add_argument("--fluid-ny", type=int, default=25)
    parser.add_argument("--fluid-nz", type=int, default=10)
    parser.add_argument("--fluid-bottom-offset", type=float, default=0.14)
    parser.add_argument("--fluid-spacing", type=float, default=0.01)
    parser.add_argument("--fluid-radius", type=float, default=0.003)
    parser.add_argument("--fluid-mass", type=float, default=0.001)
    parser.add_argument("--kernel-radius", type=float, default=0.036)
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
    parser.add_argument("--rest-density", type=float, default=None)
    parser.add_argument("--contact-compliance", type=float, default=1.0e-6)
    parser.add_argument("--contact-damping-beta", type=float, default=5000.0)
    parser.add_argument("--solid-radius", type=float, default=0.007)
    parser.add_argument("--grid-x", type=int, default=22)
    parser.add_argument("--grid-y", type=int, default=22)
    parser.add_argument("--grid-z", type=int, default=22)
    parser.add_argument("--max-particles-per-cell", type=int, default=128)
    parser.add_argument("--max-neighbors", type=int, default=512)
    parser.add_argument("--max-pair-contacts", type=int, default=524288)
    parser.add_argument("--show-window", action="store_true")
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
        "contact_compliance",
        "contact_damping_beta",
    ):
        if getattr(args, name) < 0.0:
            raise ValueError(f"--{name.replace('_', '-')} must be non-negative")
    if min(args.fluid_nx, args.fluid_ny, args.fluid_nz) < 1:
        raise ValueError("fluid dimensions must be positive")
    if args.fluid_bottom_offset <= 0.0:
        raise ValueError("--fluid-bottom-offset must be positive")
    if args.density_sor <= 0.0:
        raise ValueError("--density-sor must be positive")
    if args.rest_density is not None and args.rest_density <= 0.0:
        raise ValueError("--rest-density must be positive")
    if args.artificial_pressure_k < 0.0:
        raise ValueError("--artificial-pressure-k must be non-negative")
    if args.artificial_pressure_delta_q <= 0.0:
        raise ValueError("--artificial-pressure-delta-q must be positive")
    if min(args.grid_x, args.grid_y, args.grid_z) < 1:
        raise ValueError("grid dimensions must be positive")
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


def scaled_asset_bounds(path: Path, scale: float) -> np.ndarray:
    loaded = trimesh.load(path, process=False)
    if isinstance(loaded, trimesh.Scene):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            mesh = loaded.dump(concatenate=True)
    else:
        mesh = loaded
    bounds = np.asarray(mesh.bounds, dtype=np.float64) * float(scale)
    return bounds


def build_scene(args: argparse.Namespace) -> BuiltAssetTetrahedralShellCupWaterScene:
    local_bounds = scaled_asset_bounds(args.asset_path, args.asset_scale)
    translation = (
        args.cup_center_x - float(local_bounds[:, 0].mean()),
        args.cup_bottom_y - float(local_bounds[0, 1]),
        args.cup_center_z - float(local_bounds[:, 2].mean()),
    )
    cup_bounds = local_bounds + np.asarray(translation, dtype=np.float64)[None, :]
    fluid_origin = (
        args.cup_center_x - 0.5 * args.fluid_spacing * float(args.fluid_nx - 1),
        args.cup_bottom_y + args.fluid_bottom_offset,
        args.cup_center_z - 0.5 * args.fluid_spacing * float(args.fluid_nz - 1),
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
            grid_origin=(0.0, 0.0, 0.0),
        )
    )
    cup = scene.add_tetrahedral_shell_asset(
        path=str(args.asset_path),
        voxel_pitch=args.voxel_pitch,
        density=args.cup_density,
        youngs_modulus=args.youngs_modulus,
        poisson_ratio=args.poisson_ratio,
        damping_beta=args.cup_damping_beta,
        phase=ASSET_CUP_PHASE,
        fix_bottom=True,
        transform=AssetTransform(
            translation=translation,
            scale=args.asset_scale,
        ),
        name="asset_tetrahedral_shell_cup",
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
        density_sor=args.density_sor,
        artificial_pressure_k=args.artificial_pressure_k,
        artificial_pressure_delta_q=args.artificial_pressure_delta_q,
        rest_density=args.rest_density,
        phase=FLUID_PHASE,
        name="water_particle_block",
    )
    scene.add_particle_pair_contact(
        phase_a=FLUID_PHASE,
        phase_b=ASSET_CUP_PHASE,
        radius_a=args.fluid_radius,
        radius_b=args.solid_radius,
        compliance=args.contact_compliance,
        damping_beta=args.contact_damping_beta,
    )
    safety_max = (
        max(1.0, float(cup_bounds[1, 0]) + 0.18),
        float(cup_bounds[1, 1]) + 0.35,
        max(1.0, float(cup_bounds[1, 2]) + 0.18),
    )
    scene.add_static_box_collider(
        min_corner=(0.0, 0.0, 0.0),
        max_corner=safety_max,
        particle_radius=args.fluid_radius,
        compliance=0.0,
        damping_beta=args.contact_damping_beta,
        name="safety_bounds",
    )
    scene.build()

    if scene.state is None or scene.simulation is None or cup.range is None or fluid.range is None:
        raise RuntimeError("asset tetrahedral shell cup water scene did not build")

    positions = scene.state.x.to_numpy()[: scene.particle_count()]
    initial_cup = positions[cup.range.start : cup.range.stop].copy()
    rest_density = scene.simulation.fluid_params.rest_density if scene.simulation.fluid_params else 0.0
    return BuiltAssetTetrahedralShellCupWaterScene(
        scene=scene,
        cup_range=cup.range,
        fluid_range=fluid.range,
        initial_cup=initial_cup,
        cup_bounds=cup_bounds,
        cup_bottom_y=args.cup_bottom_y,
        rest_density=rest_density,
    )


def make_render_buffers(
    built: BuiltAssetTetrahedralShellCupWaterScene,
) -> tuple[ParticleRangeRenderBuffer, ParticleRangeRenderBuffer]:
    if built.scene.state is None:
        raise RuntimeError("scene has no state")
    return (
        ParticleRangeRenderBuffer(built.cup_range.count, built.scene.state),
        ParticleRangeRenderBuffer(built.fluid_range.count, built.scene.state),
    )


def draw_scene(
    renderer: GGUIParticleRenderer,
    built: BuiltAssetTetrahedralShellCupWaterScene,
    cup_buffer: ParticleRangeRenderBuffer,
    fluid_buffer: ParticleRangeRenderBuffer,
    args: argparse.Namespace,
) -> None:
    cup_buffer.copy_from(built.cup_range.start, built.cup_range.count)
    fluid_buffer.copy_from(built.fluid_range.start, built.fluid_range.count)
    renderer.begin_frame()
    renderer.draw_particle_field(
        cup_buffer.centers,
        built.cup_range.count,
        radius=args.solid_radius * 0.38,
        color=(0.82, 0.80, 0.73),
        opacity=0.52,
    )
    renderer.draw_particle_field(
        fluid_buffer.centers,
        built.fluid_range.count,
        radius=args.fluid_radius,
        color=(0.10, 0.48, 0.95),
    )
    renderer.end_frame()
    renderer.show()


def run_windowed_simulation(
    renderer: GGUIParticleRenderer,
    args: argparse.Namespace,
    steps: int,
) -> BuiltAssetTetrahedralShellCupWaterScene:
    built = build_scene(args)
    cup_buffer, fluid_buffer = make_render_buffers(built)

    def reset() -> None:
        nonlocal built, cup_buffer, fluid_buffer
        built = build_scene(args)
        cup_buffer, fluid_buffer = make_render_buffers(built)

    def step() -> None:
        built.scene.step()

    def draw() -> None:
        draw_scene(renderer, built, cup_buffer, fluid_buffer, args)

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


def print_stats(
    built: BuiltAssetTetrahedralShellCupWaterScene,
    args: argparse.Namespace,
    steps: int,
) -> None:
    scene = built.scene
    state = scene.state
    if state is None:
        raise RuntimeError("scene has no state")

    positions = state.x.to_numpy()[: state.count()]
    cup_positions = positions[built.cup_range.start : built.cup_range.stop]
    fluid_positions = positions[built.fluid_range.start : built.fluid_range.stop]
    cup_delta = cup_positions - built.initial_cup
    cup_displacement = np.sqrt((cup_delta * cup_delta).sum(axis=1))
    fixed_mask = np.isclose(built.initial_cup[:, 1], built.initial_cup[:, 1].min())
    mobile_mask = ~fixed_mask
    fixed_max = float(cup_displacement[fixed_mask].max()) if np.any(fixed_mask) else 0.0
    mobile_max = float(cup_displacement[mobile_mask].max()) if np.any(mobile_mask) else 0.0

    bounds = built.cup_bounds
    inside_asset_bounds = (
        (fluid_positions[:, 0] >= bounds[0, 0] - args.fluid_radius)
        & (fluid_positions[:, 0] <= bounds[1, 0] + args.fluid_radius)
        & (fluid_positions[:, 1] >= built.cup_bottom_y + 0.25 * args.fluid_radius)
        & (fluid_positions[:, 1] <= bounds[1, 1] + 3.0 * args.fluid_radius)
        & (fluid_positions[:, 2] >= bounds[0, 2] - args.fluid_radius)
        & (fluid_positions[:, 2] <= bounds[1, 2] + args.fluid_radius)
    )

    density_stats = scene.density_error_stats()
    pair_contact_stats = scene.particle_pair_contact_stats()
    spatial_stats = scene.spatial_hash_stats()
    static_contact_stats = scene.contact_stats()

    print("example asset_tetrahedral_shell_cup_water_3d")
    print("backend cuda")
    print("cup_model asset_peeled_shell_tetrahedral_hard_cup_3d")
    print("constraint_model tetrahedral_fem_strain_3d")
    print("fluid_model xpbd_density_3d")
    print(f"asset_path {args.asset_path}")
    print(f"particles {state.count()}")
    print(f"cup_particles {built.cup_range.count}")
    print(f"fluid_particles {built.fluid_range.count}")
    print(f"tetrahedral_strain_constraints {scene.tetrahedral_strain_constraint_count()}")
    print(f"triangle_strain_constraints {scene.triangle_strain_constraint_count()}")
    print(f"distance_constraints {scene.distance_constraint_count()}")
    print(f"shape_matching_constraints {scene.shape_matching_constraint_count()}")
    print(f"steps {steps}")
    print(f"simulated_seconds {steps * args.dt:.6f}")
    print(f"iterations {args.iterations}")
    print(f"substeps {args.substeps}")
    print(f"asset_scale {args.asset_scale:.6e}")
    print(f"voxel_pitch {args.voxel_pitch:.6e}")
    print(f"youngs_modulus {args.youngs_modulus:.6e}")
    print(f"poisson_ratio {args.poisson_ratio:.6e}")
    print(f"cup_damping_beta {args.cup_damping_beta:.6e}")
    print(f"density_compliance {args.density_compliance:.6e}")
    print(f"density_sor {args.density_sor:.6e}")
    print(f"fluid_viscosity_alias {args.density_damping_beta:.6e}")
    print(f"artificial_pressure_k {args.artificial_pressure_k:.6e}")
    print(f"artificial_pressure_delta_q {args.artificial_pressure_delta_q:.6e}")
    print(f"rest_density {built.rest_density:.6e}")
    print(f"avg_density_error {density_stats['avg_density_error']:.6e}")
    print(f"max_density_error {density_stats['max_density_error']:.6e}")
    print(f"fluid_min_y {float(fluid_positions[:, 1].min()):.6f}")
    print(f"fluid_max_y {float(fluid_positions[:, 1].max()):.6f}")
    print(f"fluid_in_asset_bounds_particles {int(inside_asset_bounds.sum())}")
    print(f"cup_fixed_max_displacement {fixed_max:.6e}")
    print(f"cup_mobile_max_displacement {mobile_max:.6e}")
    print(f"cup_min_y {float(cup_positions[:, 1].min()):.6f}")
    print(f"cup_max_y {float(cup_positions[:, 1].max()):.6f}")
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
                title="XPBD Asset Tetrahedral Shell Cup Water 3D",
                camera_position=(0.95, 0.72, 1.05),
                camera_lookat=(0.50, 0.27, 0.50),
                particle_radius=args.fluid_radius,
            ),
            show_window=True,
        )
        try:
            built = run_windowed_simulation(renderer, args, steps)
        finally:
            renderer.destroy()
    else:
        built = build_scene(args)
        for _ in range(steps):
            built.scene.step()

    print_stats(built, args, steps)


if __name__ == "__main__":
    main()
