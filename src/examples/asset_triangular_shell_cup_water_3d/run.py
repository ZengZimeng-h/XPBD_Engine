"""Pour water between cup.glb assets modeled as triangular XPBD shells."""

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
from xpbd.geometry.transforms import rotation_matrix_xyz
from xpbd.render.ggui_particles import (
    GGUIParticleRenderer,
    ParticleRangeRenderBuffer,
    ParticleRenderConfig,
)
from xpbd.render.genesis_style_particles import GenesisStyleParticleRenderer
from xpbd.scene import AssetTransform, ParticleRange, Scene, SceneConfig


FLUID_PHASE = 1
SHELL_CUP_PHASE = 2
DEFAULT_CUP_PATH = PROJECT_ROOT / "src" / "examples" / "assets" / "cup.glb"


@dataclass
class BuiltAssetTriangularShellCupWaterScene:
    scene: Scene
    pouring_cup_range: ParticleRange
    receiving_cup_range: ParticleRange
    fluid_range: ParticleRange
    initial_pouring_cup: np.ndarray
    initial_receiving_cup: np.ndarray
    pouring_cup_faces: np.ndarray
    receiving_cup_faces: np.ndarray
    pouring_cup_bounds: np.ndarray
    receiving_cup_bounds: np.ndarray
    rest_density: float


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-path", type=Path, default=DEFAULT_CUP_PATH)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--dt", type=float, default=1.0 / 120.0)
    parser.add_argument("--substeps", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--gravity-y", type=float, default=-9.81)

    parser.add_argument("--asset-scale", type=float, default=0.18)
    parser.add_argument("--cluster-pitch", type=float, default=0.04)
    parser.add_argument("--max-edge-length", type=float, default=0.035)
    parser.add_argument("--shell-thickness", type=float, default=0.08)
    parser.add_argument("--cup-density", type=float, default=950.0)
    parser.add_argument("--youngs-modulus", type=float, default=1.0e7)
    parser.add_argument("--poisson-ratio", type=float, default=0.32)
    parser.add_argument("--cup-damping-beta", type=float, default=0.06)
    parser.add_argument("--bending-compliance", type=float, default=1.0e-4)
    parser.add_argument("--bending-damping-beta", type=float, default=0.04)

    parser.add_argument("--fluid-nx", type=int, default=10)
    parser.add_argument("--fluid-ny", type=int, default=25)
    parser.add_argument("--fluid-nz", type=int, default=10)
    parser.add_argument("--fluid-spacing", type=float, default=0.01)
    parser.add_argument("--fluid-radius", type=float, default=0.005)
    parser.add_argument("--fluid-mass", type=float, default=0.001)
    parser.add_argument("--kernel-radius", type=float, default=0.036)
    parser.add_argument("--fluid-opacity", type=float, default=0.72)
    parser.add_argument("--density-compliance", type=float, default=1.0e-6)
    parser.add_argument("--density-sor", "--density-relaxation", dest="density_sor", type=float, default=0.2)
    parser.add_argument(
        "--density-damping-beta",
        "--fluid-viscosity",
        dest="density_damping_beta",
        type=float,
        default=5000.0,
    )
    parser.add_argument("--artificial-pressure-k", type=float, default=0)
    parser.add_argument("--artificial-pressure-delta-q", type=float, default=0.1)
    parser.add_argument("--rest-density", type=float, default=None)

    parser.add_argument("--solid-radius", type=float, default=0.03)
    parser.add_argument("--solid-opacity", type=float, default=0.08)
    parser.add_argument("--solid-mass", type=float, default=1.0e-4)
    parser.add_argument("--solid-density-scale", type=float, default=1.0)
    parser.add_argument("--contact-compliance", type=float, default=1.0e-6)
    parser.add_argument("--contact-damping-beta", type=float, default=5000.0)

    parser.add_argument("--pour-angle", type=float, default=1.15)
    parser.add_argument("--pour-angular-velocity", type=float, default=-1.0)
    parser.add_argument("--grid-x", type=int, default=48)
    parser.add_argument("--grid-y", type=int, default=48)
    parser.add_argument("--grid-z", type=int, default=36)
    parser.add_argument("--grid-origin-x", type=float, default=0.0)
    parser.add_argument("--grid-origin-y", type=float, default=-0.1)
    parser.add_argument("--grid-origin-z", type=float, default=0.0)
    parser.add_argument("--max-particles-per-cell", type=int, default=128)
    parser.add_argument("--max-neighbors", type=int, default=512)
    parser.add_argument("--max-pair-contacts", type=int, default=524288)
    parser.add_argument("--show-window", action="store_true")
    parser.add_argument("--keep-open", action="store_true")
    parser.add_argument("--realtime", action="store_true")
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
        "asset_scale",
        "cluster_pitch",
        "shell_thickness",
        "cup_density",
        "youngs_modulus",
        "fluid_spacing",
        "fluid_radius",
        "fluid_mass",
        "kernel_radius",
        "solid_radius",
        "solid_mass",
        "max_particles_per_cell",
        "max_neighbors",
        "max_pair_contacts",
    ):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.max_edge_length < 0.0:
        raise ValueError("--max-edge-length must be non-negative")
    if args.poisson_ratio < 0.0 or args.poisson_ratio >= 0.49:
        raise ValueError("--poisson-ratio must be in [0, 0.49)")
    for name in (
        "cup_damping_beta",
        "bending_compliance",
        "bending_damping_beta",
        "density_compliance",
        "density_damping_beta",
        "contact_compliance",
        "contact_damping_beta",
        "artificial_pressure_k",
    ):
        if getattr(args, name) < 0.0:
            raise ValueError(f"--{name.replace('_', '-')} must be non-negative")
    if min(args.fluid_nx, args.fluid_ny, args.fluid_nz) < 1:
        raise ValueError("fluid dimensions must be positive")
    if args.rest_density is not None and args.rest_density <= 0.0:
        raise ValueError("--rest-density must be positive")
    if args.artificial_pressure_delta_q <= 0.0:
        raise ValueError("--artificial-pressure-delta-q must be positive")
    if not 0.0 <= args.fluid_opacity <= 1.0:
        raise ValueError("--fluid-opacity must be between 0 and 1")
    if not 0.0 <= args.solid_opacity <= 1.0:
        raise ValueError("--solid-opacity must be between 0 and 1")
    if args.solid_density_scale < 0.0:
        raise ValueError("--solid-density-scale must be non-negative")
    if args.pour_angle < 0.0:
        raise ValueError("--pour-angle must be non-negative")
    if min(args.grid_x, args.grid_y, args.grid_z) < 1:
        raise ValueError("grid dimensions must be positive")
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
        translation=(0.45, 0.1, 0.45),
        rotation_euler=(0.0, 0.0, 0.0),
        scale=args.asset_scale,
    )


def transformed_asset_bounds(path: Path, transform: AssetTransform) -> np.ndarray:
    loaded = trimesh.load(path, process=False)
    if isinstance(loaded, trimesh.Scene):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            mesh = loaded.dump(concatenate=True)
    else:
        mesh = loaded
    if isinstance(transform.scale, tuple):
        scale = np.asarray(transform.scale, dtype=np.float64)
    else:
        scale = np.full(3, float(transform.scale), dtype=np.float64)
    vertices = np.asarray(mesh.vertices, dtype=np.float64) * scale[None, :]
    rotation = rotation_matrix_xyz(transform.rotation_euler)
    translation = np.asarray(transform.translation, dtype=np.float64)
    world = vertices @ rotation.T + translation[None, :]
    return np.stack((world.min(axis=0), world.max(axis=0))).astype(np.float64)


def build_scene(args: argparse.Namespace) -> BuiltAssetTriangularShellCupWaterScene:
    pouring_transform = pouring_cup_transform(args)
    receiving_transform = receiving_cup_transform(args)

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
    pouring_cup = scene.add_triangular_shell_asset(
        path=str(args.asset_path),
        cluster_pitch=args.cluster_pitch,
        thickness=args.shell_thickness,
        density=args.cup_density,
        youngs_modulus=args.youngs_modulus,
        poisson_ratio=args.poisson_ratio,
        damping_beta=args.cup_damping_beta,
        bending_compliance=args.bending_compliance,
        bending_damping_beta=args.bending_damping_beta,
        max_edge_length=args.max_edge_length,
        phase=SHELL_CUP_PHASE,
        fix_bottom=False,
        motion="kinematic",
        frame_control="free",
        transform=pouring_transform,
        name="triangular_shell_pouring_cup",
    )
    receiving_cup = scene.add_triangular_shell_asset(
        path=str(args.asset_path),
        cluster_pitch=args.cluster_pitch,
        thickness=args.shell_thickness,
        density=args.cup_density,
        youngs_modulus=args.youngs_modulus,
        poisson_ratio=args.poisson_ratio,
        damping_beta=args.cup_damping_beta,
        bending_compliance=args.bending_compliance,
        bending_damping_beta=args.bending_damping_beta,
        max_edge_length=args.max_edge_length,
        phase=SHELL_CUP_PHASE,
        fix_bottom=True,
        motion="dynamic",
        frame_control="free",
        transform=receiving_transform,
        name="triangular_shell_receiving_cup",
    )
    fluid = scene.add_fluid_block(
        shape=(args.fluid_nx, args.fluid_ny, args.fluid_nz),
        origin=(0.1, 0.45, 0.4),
        spacing=args.fluid_spacing,
        particle_mass=args.fluid_mass,
        particle_radius=args.fluid_radius,
        kernel_radius=args.kernel_radius,
        density_compliance=args.density_compliance,
        density_sor=args.density_sor,
        density_damping_beta=args.density_damping_beta,
        rest_density=args.rest_density,
        artificial_pressure_k=args.artificial_pressure_k,
        artificial_pressure_delta_q=args.artificial_pressure_delta_q,
        phase=FLUID_PHASE,
        name="fluid_near_triangular_shell_pouring_cup",
    )
    scene.add_fluid_density_support(
        phase=SHELL_CUP_PHASE,
        particle_mass=args.solid_mass,
        sampling_scale=args.solid_density_scale,
    )
    scene.add_particle_pair_contact(
        phase_a=FLUID_PHASE,
        phase_b=SHELL_CUP_PHASE,
        radius_a=args.fluid_radius,
        radius_b=args.solid_radius,
        compliance=args.contact_compliance,
        damping_beta=args.contact_damping_beta,
    )
    scene.add_static_box_collider(
        min_corner=(0.0, -0.10, 0.0),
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
        raise RuntimeError("asset triangular shell cup water scene did not build")

    positions = scene.state.x.to_numpy()[: scene.particle_count()]
    return BuiltAssetTriangularShellCupWaterScene(
        scene=scene,
        pouring_cup_range=pouring_cup.range,
        receiving_cup_range=receiving_cup.range,
        fluid_range=fluid.range,
        initial_pouring_cup=positions[pouring_cup.range.start : pouring_cup.range.stop].copy(),
        initial_receiving_cup=positions[receiving_cup.range.start : receiving_cup.range.stop].copy(),
        pouring_cup_faces=shell_faces_for_range(scene, pouring_cup.range),
        receiving_cup_faces=shell_faces_for_range(scene, receiving_cup.range),
        pouring_cup_bounds=transformed_asset_bounds(args.asset_path, pouring_transform),
        receiving_cup_bounds=transformed_asset_bounds(args.asset_path, receiving_transform),
        rest_density=scene.simulation.fluid_params.rest_density,
    )


def shell_faces_for_range(scene: Scene, particle_range: ParticleRange) -> np.ndarray:
    simulation = scene.simulation
    if simulation is None or simulation.triangle_strain_constraints is None:
        return np.zeros((0, 3), dtype=np.int32)
    constraints = simulation.triangle_strain_constraints
    count = constraints.count()
    triangles = np.stack(
        (
            constraints.particle_a.to_numpy()[:count],
            constraints.particle_b.to_numpy()[:count],
            constraints.particle_c.to_numpy()[:count],
        ),
        axis=1,
    )
    mask = np.all(
        (triangles >= particle_range.start) & (triangles < particle_range.stop),
        axis=1,
    )
    return np.ascontiguousarray(triangles[mask] - particle_range.start, dtype=np.int32)


def make_render_buffers(
    built: BuiltAssetTriangularShellCupWaterScene,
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
    built: BuiltAssetTriangularShellCupWaterScene,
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
    renderer: GGUIParticleRenderer,
    args: argparse.Namespace,
    steps: int,
) -> BuiltAssetTriangularShellCupWaterScene:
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


def run_headless_simulation(args: argparse.Namespace, steps: int) -> BuiltAssetTriangularShellCupWaterScene:
    built = build_scene(args)
    for _ in range(steps):
        built.scene.step()
    return built


def triangle_edge_stats(initial_positions: np.ndarray, faces: np.ndarray) -> tuple[float, float]:
    if len(faces) == 0:
        return 0.0, 0.0
    edges = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    lengths = np.linalg.norm(
        initial_positions[edges[:, 0]] - initial_positions[edges[:, 1]],
        axis=1,
    )
    bottom_y = float(initial_positions[:, 1].min())
    edge_mid_y = 0.5 * (initial_positions[edges[:, 0], 1] + initial_positions[edges[:, 1], 1])
    bottom_edges = lengths[edge_mid_y <= bottom_y + 0.05]
    bottom_max = float(bottom_edges.max()) if len(bottom_edges) > 0 else 0.0
    return float(lengths.max()), bottom_max


def displacement_stats(initial: np.ndarray, current: np.ndarray) -> tuple[int, float, float]:
    delta = current - initial
    displacement = np.sqrt((delta * delta).sum(axis=1))
    fixed_mask = np.isclose(initial[:, 1], initial[:, 1].min())
    mobile_mask = ~fixed_mask
    fixed_max = float(displacement[fixed_mask].max()) if np.any(fixed_mask) else 0.0
    mobile_max = float(displacement[mobile_mask].max()) if np.any(mobile_mask) else 0.0
    bottom_count = int((initial[:, 1] <= initial[:, 1].min() + 0.05).sum())
    return bottom_count, fixed_max, mobile_max


def particles_in_bounds(
    positions: np.ndarray,
    bounds: np.ndarray,
    radius: float,
) -> np.ndarray:
    return (
        (positions[:, 0] >= bounds[0, 0] - radius)
        & (positions[:, 0] <= bounds[1, 0] + radius)
        & (positions[:, 1] >= bounds[0, 1] - radius)
        & (positions[:, 1] <= bounds[1, 1] + 3.0 * radius)
        & (positions[:, 2] >= bounds[0, 2] - radius)
        & (positions[:, 2] <= bounds[1, 2] + radius)
    )


def print_stats(
    built: BuiltAssetTriangularShellCupWaterScene,
    args: argparse.Namespace,
    steps: int,
) -> None:
    scene = built.scene
    state = scene.state
    if state is None:
        raise RuntimeError("scene has no state")

    positions = state.x.to_numpy()[: state.count()]
    pouring_positions = positions[built.pouring_cup_range.start : built.pouring_cup_range.stop]
    receiving_positions = positions[built.receiving_cup_range.start : built.receiving_cup_range.stop]
    fluid_positions = positions[built.fluid_range.start : built.fluid_range.stop]

    pouring_bottom, pouring_fixed, pouring_mobile = displacement_stats(
        built.initial_pouring_cup,
        pouring_positions,
    )
    receiving_bottom, receiving_fixed, receiving_mobile = displacement_stats(
        built.initial_receiving_cup,
        receiving_positions,
    )
    pouring_edge, pouring_bottom_edge = triangle_edge_stats(
        built.initial_pouring_cup,
        built.pouring_cup_faces,
    )
    receiving_edge, receiving_bottom_edge = triangle_edge_stats(
        built.initial_receiving_cup,
        built.receiving_cup_faces,
    )
    cup_max_edge = max(pouring_edge, receiving_edge)
    cup_bottom_max_edge = max(pouring_bottom_edge, receiving_bottom_edge)

    current_pouring_bounds = np.stack((pouring_positions.min(axis=0), pouring_positions.max(axis=0)))
    current_receiving_bounds = np.stack((receiving_positions.min(axis=0), receiving_positions.max(axis=0)))
    inside_cup_bounds = particles_in_bounds(
        fluid_positions,
        current_pouring_bounds,
        args.fluid_radius,
    ) | particles_in_bounds(
        fluid_positions,
        current_receiving_bounds,
        args.fluid_radius,
    )

    density_stats = scene.density_error_stats()
    pair_contact_stats = scene.particle_pair_contact_stats()
    spatial_stats = scene.spatial_hash_stats()
    static_contact_stats = scene.contact_stats()
    simulated_seconds = steps * args.dt
    pouring_angle_z = args.pour_angular_velocity * simulated_seconds

    print("example asset_triangular_shell_cup_water_3d")
    print("backend cuda")
    print("cup_model asset_single_layer_triangular_shell_cup_3d")
    print("constraint_model triangle_fem_strain_3d_surface")
    print("bending_model opposite_vertex_distance_hinges")
    print("fluid_model xpbd_density_3d")
    print("scene_mode pouring_triangular_shell_cups")
    print(f"asset_path {args.asset_path}")
    print(f"particles {state.count()}")
    print(f"cup_particles {built.pouring_cup_range.count + built.receiving_cup_range.count}")
    print(f"pouring_cup_particles {built.pouring_cup_range.count}")
    print(f"receiving_cup_particles {built.receiving_cup_range.count}")
    print(f"cup_bottom_particles {pouring_bottom + receiving_bottom}")
    print(f"pouring_cup_bottom_particles {pouring_bottom}")
    print(f"receiving_cup_bottom_particles {receiving_bottom}")
    print(f"fluid_particles {built.fluid_range.count}")
    print(f"triangle_strain_constraints {scene.triangle_strain_constraint_count()}")
    print(f"tetrahedral_strain_constraints {scene.tetrahedral_strain_constraint_count()}")
    print(f"distance_constraints {scene.distance_constraint_count()}")
    print(f"shape_matching_constraints {scene.shape_matching_constraint_count()}")
    print(f"steps {steps}")
    print(f"simulated_seconds {simulated_seconds:.6f}")
    print(f"iterations {args.iterations}")
    print(f"substeps {args.substeps}")
    print(f"asset_scale {args.asset_scale:.6e}")
    print(f"cluster_pitch {args.cluster_pitch:.6e}")
    print(f"max_edge_length {args.max_edge_length:.6e}")
    print(f"cup_max_edge_length {cup_max_edge:.6e}")
    print(f"cup_bottom_max_edge_length {cup_bottom_max_edge:.6e}")
    print(f"shell_thickness {args.shell_thickness:.6e}")
    print(f"youngs_modulus {args.youngs_modulus:.6e}")
    print(f"poisson_ratio {args.poisson_ratio:.6e}")
    print(f"bending_compliance {args.bending_compliance:.6e}")
    print(f"pour_angle {args.pour_angle:.6e}")
    print(f"pour_angular_velocity {args.pour_angular_velocity:.6e}")
    print(f"pouring_cup_angle_z {pouring_angle_z:.6e}")
    print(f"fluid_particle_mass {args.fluid_mass:.9e}")
    print(f"solid_particle_mass {args.solid_mass:.9e}")
    print(f"fluid_total_mass {args.fluid_mass * built.fluid_range.count:.9e}")
    print(f"kernel_radius {args.kernel_radius:.6e}")
    print(f"density_compliance {args.density_compliance:.6e}")
    print(f"density_damping_beta {args.density_damping_beta:.6e}")
    print(f"fluid_viscosity_alias {args.density_damping_beta:.6e}")
    print(f"density_sor {args.density_sor:.6e}")
    print(f"solid_density_scale {args.solid_density_scale:.6e}")
    print(f"artificial_pressure_k {args.artificial_pressure_k:.6e}")
    print(f"artificial_pressure_delta_q {args.artificial_pressure_delta_q:.6e}")
    print(f"rest_density {built.rest_density:.6e}")
    print(f"avg_density_error {density_stats['avg_density_error']:.6e}")
    print(f"max_density_error {density_stats['max_density_error']:.6e}")
    print(f"fluid_min_y {float(fluid_positions[:, 1].min()):.6f}")
    print(f"fluid_max_y {float(fluid_positions[:, 1].max()):.6f}")
    print(f"fluid_in_asset_bounds_particles {int(inside_cup_bounds.sum())}")
    print(f"fluid_in_cup_bounds_particles {int(inside_cup_bounds.sum())}")
    print(f"cup_fixed_max_displacement {receiving_fixed:.6e}")
    print(f"cup_mobile_max_displacement {max(pouring_mobile, receiving_mobile):.6e}")
    print(f"pouring_cup_fixed_max_displacement {pouring_fixed:.6e}")
    print(f"pouring_cup_mobile_max_displacement {pouring_mobile:.6e}")
    print(f"receiving_cup_fixed_max_displacement {receiving_fixed:.6e}")
    print(f"receiving_cup_mobile_max_displacement {receiving_mobile:.6e}")
    print(f"cup_min_y {float(min(pouring_positions[:, 1].min(), receiving_positions[:, 1].min())):.6f}")
    print(f"cup_max_y {float(max(pouring_positions[:, 1].max(), receiving_positions[:, 1].max())):.6f}")
    print(f"max_pair_contacts_seen {pair_contact_stats['max_pair_contacts_seen']}")
    print(f"pair_contact_overflows {pair_contact_stats['pair_contact_overflows']}")
    print(f"max_pair_contact_violation {pair_contact_stats['max_pair_contact_violation']:.6e}")
    print(f"contact_compliance {args.contact_compliance:.6e}")
    print(f"contact_damping_beta {args.contact_damping_beta:.6e}")
    print(f"max_static_contacts_seen {static_contact_stats['max_contacts_seen']}")
    print(f"static_contact_overflows {static_contact_stats['contact_overflows']}")
    print(f"cell_overflows {spatial_stats['cell_overflows']}")
    print(f"neighbor_overflows {spatial_stats['neighbor_overflows']}")
    print("render_backend genesis_style_particles")
    print("solid_render_mode particle_transparent")
    print(f"solid_opacity {args.solid_opacity:.6e}")
    print("fluid_render_mode particle_transparent")
    print(f"fluid_opacity {args.fluid_opacity:.6e}")
    print(f"show_window {args.show_window}")
    print(f"keep_open {args.keep_open}")
    print(f"realtime {args.realtime}")


def main() -> None:
    args = parse_args()
    validate_args(args)
    init_taichi_cuda()
    steps = simulation_steps(args)

    if args.show_window:
        renderer = GenesisStyleParticleRenderer(
            ParticleRenderConfig(
                title="XPBD Triangular Shell Cup Pouring",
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
