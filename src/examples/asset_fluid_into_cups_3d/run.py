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
from xpbd.geometry import TriangleMeshData, load_mesh_triangles, rotation_matrix_xyz
from xpbd.render.ggui_particles import (
    GGUIParticleRenderer,
    ParticleRangeRenderBuffer,
    ParticleRenderConfig,
)
from xpbd.render.fluid_surface import FluidSurfaceConfig, FluidSurfaceReconstructor
from xpbd.render.genesis_style_particles import GenesisStyleParticleRenderer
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--dt", type=float, default=1.0 / 120.0)
    parser.add_argument("--substeps", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--gravity-y", type=float, default=-9.81)
    parser.add_argument("--fluid-nx", type=int, default=10)
    parser.add_argument("--fluid-ny", type=int, default=25)
    parser.add_argument("--fluid-nz", type=int, default=10)
    parser.add_argument("--fluid-spacing", type=float, default=0.01)
    parser.add_argument("--fluid-radius", type=float, default=0.005)
    parser.add_argument("--fluid-mass", type=float, default=0.001)
    parser.add_argument("--kernel-radius", type=float, default=0.036)
    parser.add_argument("--fluid-render-mode", choices=("particle", "recon", "recon_particles"), default="particle")
    parser.add_argument("--fluid-recon-backend", type=str, default="splashsurf")
    parser.add_argument("--fluid-opacity", type=float, default=0.72)
    parser.add_argument("--fluid-surface-opacity", type=float, default=0.8)
    parser.add_argument("--fluid-surface-voxel-size", type=float, default=0.012)
    parser.add_argument("--fluid-surface-radius-scale", type=float, default=2.6)
    parser.add_argument("--fluid-surface-iso-level", type=float, default=0.35)
    parser.add_argument("--fluid-surface-update-every", type=int, default=4)
    parser.add_argument("--fluid-surface-max-cells", type=int, default=600000)
    parser.add_argument("--density-compliance", type=float, default=1.0e-6)
    parser.add_argument("--density-sor", "--density-relaxation", dest="density_sor", type=float, default=0.2)
    parser.add_argument(
        "--density-damping-beta",
        "--fluid-viscosity",
        dest="density_damping_beta",
        type=float,
        default=5000,
    )
    parser.add_argument("--artificial-pressure-k", type=float, default=0)
    parser.add_argument("--artificial-pressure-delta-q", type=float, default=0.1)
    parser.add_argument("--asset-spacing", type=float, default=0.01)
    parser.add_argument("--asset-scale", type=float, default=0.18)
    parser.add_argument("--solid-radius", type=float, default=0.02)
    parser.add_argument("--solid-opacity", type=float, default=0.2)
    parser.add_argument("--solid-mass", type=float, default=1.0e-4)
    parser.add_argument("--solid-density-scale", type=float, default=1.0)
    parser.add_argument("--asset-stiffness", type=float, default=0.8)
    parser.add_argument("--cup-softness", type=float, default=0.8)
    parser.add_argument("--contact-compliance", type=float, default=1.0e-6)
    parser.add_argument("--contact-damping-beta", type=float, default=5000.0)
    parser.add_argument("--pour-angle", type=float, default=1.15)
    parser.add_argument("--pour-angular-velocity", type=float, default=-1.0)
    parser.add_argument("--max-particles-per-cell", type=int, default=128)
    parser.add_argument("--max-neighbors", type=int, default=512)
    parser.add_argument("--max-pair-contacts", type=int, default=524288)
    parser.add_argument("--show-window", action="store_true")
    parser.add_argument("--render-backend", choices=("genesis", "ggui"), default="genesis")
    parser.add_argument(
        "--solid-render-mode",
        choices=("particle", "mesh", "wireframe", "mesh_wireframe"),
        default="particle",
    )
    parser.add_argument("--solid-wireframe-width", type=float, default=1.0)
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
    if args.render_backend != "genesis" and args.solid_render_mode != "particle":
        raise ValueError("--solid-render-mode mesh modes require --render-backend genesis")
    if args.render_backend != "genesis" and args.fluid_render_mode != "particle":
        raise ValueError("--fluid-render-mode recon modes require --render-backend genesis")
    recon_backend = args.fluid_recon_backend.lower()
    if not (
        "splashsurf" in recon_backend
        or "openvdb" in recon_backend
        or "metaball" in recon_backend
    ):
        raise ValueError("--fluid-recon-backend must contain splashsurf, openvdb, or metaball")
    if args.fluid_opacity < 0.0 or args.fluid_opacity > 1.0:
        raise ValueError("--fluid-opacity must be between 0 and 1")
    if args.fluid_surface_opacity < 0.0 or args.fluid_surface_opacity > 1.0:
        raise ValueError("--fluid-surface-opacity must be between 0 and 1")
    if args.fluid_surface_voxel_size <= 0.0:
        raise ValueError("--fluid-surface-voxel-size must be positive")
    if args.fluid_surface_radius_scale <= 0.0:
        raise ValueError("--fluid-surface-radius-scale must be positive")
    if args.fluid_surface_iso_level <= 0.0:
        raise ValueError("--fluid-surface-iso-level must be positive")
    if args.fluid_surface_update_every < 1:
        raise ValueError("--fluid-surface-update-every must be at least 1")
    if args.fluid_surface_max_cells <= 0:
        raise ValueError("--fluid-surface-max-cells must be positive")
    if args.solid_opacity < 0.0 or args.solid_opacity > 1.0:
        raise ValueError("--solid-opacity must be between 0 and 1")
    if args.solid_wireframe_width <= 0.0:
        raise ValueError("--solid-wireframe-width must be positive")
    if args.asset_stiffness < 0.0 or args.asset_stiffness > 1.0:
        raise ValueError("--asset-stiffness must be between 0 and 1")
    if args.cup_softness is not None and (args.cup_softness < 0.0 or args.cup_softness > 1.0):
        raise ValueError("--cup-softness must be between 0 and 1")
    if args.density_damping_beta < 0.0:
        raise ValueError("--density-damping-beta/--fluid-viscosity must be non-negative")
    if args.contact_damping_beta < 0.0:
        raise ValueError("--contact-damping-beta must be non-negative")
    if args.contact_compliance < 0.0:
        raise ValueError("--contact-compliance must be non-negative")
    if args.artificial_pressure_k < 0.0:
        raise ValueError("--artificial-pressure-k must be non-negative")
    if args.artificial_pressure_delta_q <= 0.0:
        raise ValueError("--artificial-pressure-delta-q must be positive")


def simulation_steps(args: argparse.Namespace) -> int:
    if args.duration is None:
        return args.steps
    return math.ceil(args.duration / args.dt)


def cup_shape_matching_stiffness(args: argparse.Namespace) -> float:
    if args.cup_softness is None:
        return args.asset_stiffness
    return 1.0 - args.cup_softness


def cup_asset_path() -> Path:
    return PROJECT_ROOT / "src" / "examples" / "assets" / "cup.glb"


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


def build_scene(args: argparse.Namespace) -> BuiltAssetCupsScene:
    cup_path = cup_asset_path()
    cup_stiffness = cup_shape_matching_stiffness(args)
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

    pouring_cup = scene.add_deformable_asset(
        path=str(cup_path),
        sampling_mode="surface",
        spacing=args.asset_spacing,
        particle_mass=args.solid_mass,
        particle_radius=args.solid_radius,
        phase=SOLID_PHASE,
        motion="dynamic",
        transform=pouring_cup_transform(args),
        shape_matching_stiffness=cup_stiffness,
        participates_in_fluid_density=False,
        # Fixed center plus prescribed pour rotation; particle residuals still deform.
        frame_control="fixed_frame",
        name="soft_source_cup_asset",
    )
    receiving_cup = scene.add_deformable_asset(
        path=str(cup_path),
        sampling_mode="surface",
        spacing=args.asset_spacing,
        particle_mass=args.solid_mass,
        particle_radius=args.solid_radius,
        phase=SOLID_PHASE,
        motion="dynamic",
        transform=receiving_cup_transform(args),
        shape_matching_stiffness=cup_stiffness,
        participates_in_fluid_density=True,
        # Fixed frame, so only local soft deformation remains.
        frame_control="fixed_frame",
        name="soft_receiving_cup_asset",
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


def load_cup_visual_mesh(args: argparse.Namespace) -> TriangleMeshData:
    return load_mesh_triangles(
        cup_asset_path(),
        transform=AssetTransform(scale=args.asset_scale),
    )


def visual_mesh_vertices(
    mesh: TriangleMeshData,
    transform: AssetTransform,
    time_seconds: float,
) -> np.ndarray:
    local_vertices = mesh.vertices
    local_center = local_vertices.mean(axis=0)
    initial_rotation = rotation_matrix_xyz(transform.rotation_euler)
    target_euler = (
        transform.rotation_euler[0] + transform.angular_velocity[0] * time_seconds,
        transform.rotation_euler[1] + transform.angular_velocity[1] * time_seconds,
        transform.rotation_euler[2] + transform.angular_velocity[2] * time_seconds,
    )
    target_rotation = rotation_matrix_xyz(target_euler)
    translation = np.asarray(transform.translation, dtype=np.float32)
    anchor_center = initial_rotation @ local_center + translation
    return np.ascontiguousarray(
        (local_vertices - local_center[None, :]) @ target_rotation.T
        + anchor_center[None, :],
        dtype=np.float32,
    )


def current_time_seconds(built: BuiltAssetCupsScene) -> float:
    if built.scene.simulation is None:
        return 0.0
    return float(built.scene.simulation.time_seconds)


def current_frame_index(built: BuiltAssetCupsScene) -> int:
    if built.scene.simulation is None:
        return 0
    return int(built.scene.simulation.step_count)


def make_fluid_surface_reconstructor(args: argparse.Namespace) -> FluidSurfaceReconstructor:
    support_radius = max(
        args.fluid_surface_radius_scale * args.fluid_radius,
        1.5 * args.fluid_surface_voxel_size,
    )
    return FluidSurfaceReconstructor(
        FluidSurfaceConfig(
            particle_radius=args.fluid_radius,
            voxel_size=args.fluid_surface_voxel_size,
            support_radius=support_radius,
            recon_backend=args.fluid_recon_backend,
            iso_level=args.fluid_surface_iso_level,
            max_grid_cells=args.fluid_surface_max_cells,
            update_every=args.fluid_surface_update_every,
        )
    )


def draw_scene(
    renderer: GGUIParticleRenderer,
    built: BuiltAssetCupsScene,
    pouring_buffer: ParticleRangeRenderBuffer,
    receiving_buffer: ParticleRangeRenderBuffer,
    fluid_buffer: ParticleRangeRenderBuffer,
    args: argparse.Namespace,
    cup_mesh: TriangleMeshData | None = None,
    fluid_surface: FluidSurfaceReconstructor | None = None,
) -> None:
    pouring_buffer.copy_from(built.pouring_cup_range.start, built.pouring_cup_range.count)
    receiving_buffer.copy_from(built.receiving_cup_range.start, built.receiving_cup_range.count)
    fluid_buffer.copy_from(built.fluid_range.start, built.fluid_range.count)

    renderer.begin_frame()
    draw_fluid(renderer, built, fluid_buffer, args, fluid_surface)
    time_seconds = current_time_seconds(built)
    draw_solid_cup(
        renderer,
        args,
        cup_mesh,
        pouring_buffer,
        built.pouring_cup_range.count,
        pouring_cup_transform(args),
        (0.88, 0.62, 0.24),
        time_seconds,
    )
    draw_solid_cup(
        renderer,
        args,
        cup_mesh,
        receiving_buffer,
        built.receiving_cup_range.count,
        receiving_cup_transform(args),
        (0.55, 0.58, 0.64),
        time_seconds,
    )
    renderer.end_frame()
    renderer.show()


def draw_fluid(
    renderer: GGUIParticleRenderer,
    built: BuiltAssetCupsScene,
    fluid_buffer: ParticleRangeRenderBuffer,
    args: argparse.Namespace,
    fluid_surface: FluidSurfaceReconstructor | None,
) -> None:
    mode = args.fluid_render_mode
    if mode in ("recon", "recon_particles"):
        if fluid_surface is None:
            raise RuntimeError("fluid recon render mode requires a surface reconstructor")
        mesh = fluid_surface.reconstruct_if_needed(
            fluid_buffer.centers,
            built.fluid_range.count,
            current_frame_index(built),
        )
        if mesh.face_count > 0:
            renderer.draw_triangle_mesh(
                mesh.vertices,
                mesh.faces,
                color=(0.05, 0.52, 1.0),
                opacity=args.fluid_surface_opacity,
            )

    if mode in ("particle", "recon_particles"):
        opacity = args.fluid_opacity if mode == "particle" else min(args.fluid_opacity, 0.28)
        renderer.draw_particle_field(
            fluid_buffer.centers,
            built.fluid_range.count,
            radius=args.fluid_radius,
            color=(0.05, 0.52, 1.0),
            opacity=opacity,
        )


def draw_solid_cup(
    renderer: GGUIParticleRenderer,
    args: argparse.Namespace,
    cup_mesh: TriangleMeshData | None,
    particle_buffer: ParticleRangeRenderBuffer,
    particle_count: int,
    transform: AssetTransform,
    color: tuple[float, float, float],
    time_seconds: float,
) -> None:
    mode = args.solid_render_mode
    if mode == "particle":
        renderer.draw_particle_field(
            particle_buffer.centers,
            particle_count,
            radius=args.solid_radius * 0.7,
            color=color,
            opacity=args.solid_opacity,
        )
        return
    if cup_mesh is None:
        raise RuntimeError("solid mesh render mode requires a cup visual mesh")

    vertices = visual_mesh_vertices(cup_mesh, transform, time_seconds)
    if mode in ("mesh", "mesh_wireframe"):
        renderer.draw_triangle_mesh(
            vertices,
            cup_mesh.faces,
            color=color,
            opacity=args.solid_opacity,
        )
    if mode in ("wireframe", "mesh_wireframe"):
        renderer.draw_wireframe_mesh(
            vertices,
            cup_mesh.faces,
            color=color,
            opacity=max(args.solid_opacity, 0.65),
            line_width=args.solid_wireframe_width,
        )


def run_windowed_simulation(
    renderer: GGUIParticleRenderer,
    args: argparse.Namespace,
    steps: int,
) -> BuiltAssetCupsScene:
    built = build_scene(args)
    pouring_buffer, receiving_buffer, fluid_buffer = make_render_buffers(built)
    cup_mesh = load_cup_visual_mesh(args) if args.solid_render_mode != "particle" else None
    fluid_surface = make_fluid_surface_reconstructor(args) if args.fluid_render_mode != "particle" else None

    def reset() -> None:
        nonlocal built, pouring_buffer, receiving_buffer, fluid_buffer, fluid_surface
        built = build_scene(args)
        pouring_buffer, receiving_buffer, fluid_buffer = make_render_buffers(built)
        fluid_surface = make_fluid_surface_reconstructor(args) if args.fluid_render_mode != "particle" else None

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
            cup_mesh,
            fluid_surface,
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
    print(f"fluid_particle_mass {args.fluid_mass:.9e}")
    print(f"solid_particle_mass {args.solid_mass:.9e}")
    print(f"fluid_total_mass {args.fluid_mass * built.fluid_range.count:.9e}")
    print(f"pouring_cup_total_mass {args.solid_mass * built.pouring_cup_range.count:.9e}")
    print(f"receiving_cup_total_mass {args.solid_mass * built.receiving_cup_range.count:.9e}")
    print(f"steps {steps}")
    print(f"rest_density {built.rest_density:.6f}")
    print(f"avg_density_error {density_stats['avg_density_error']:.6e}")
    print(f"avg_density_violation {density_stats['avg_density_violation']:.6e}")
    print(f"max_density_violation {density_stats['max_density_violation']:.6e}")
    print(f"density_damping_beta {args.density_damping_beta:.6e}")
    print(f"fluid_viscosity_alias {args.density_damping_beta:.6e}")
    print(f"artificial_pressure_k {args.artificial_pressure_k:.6e}")
    print(f"artificial_pressure_delta_q {args.artificial_pressure_delta_q:.6e}")
    print(f"asset_stiffness {cup_shape_matching_stiffness(args):.6f}")
    if args.cup_softness is not None:
        print(f"cup_softness {args.cup_softness:.6f}")
    print(f"contact_compliance {args.contact_compliance:.6e}")
    print(f"contact_damping_beta {args.contact_damping_beta:.6e}")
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
        renderer_cls = GenesisStyleParticleRenderer if args.render_backend == "genesis" else GGUIParticleRenderer
        renderer = renderer_cls(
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
