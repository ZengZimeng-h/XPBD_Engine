"""Drop cup.glb as a tetrahedral XPBD elastic shell onto a floor."""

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


CUP_PHASE = 2
DEFAULT_CUP_PATH = PROJECT_ROOT / "src" / "examples" / "assets" / "cup.glb"


@dataclass
class BuiltAssetTetrahedralShellCupDropScene:
    scene: Scene
    cup_range: ParticleRange
    initial_cup: np.ndarray
    cup_bounds: np.ndarray
    floor_y: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-path", type=Path, default=DEFAULT_CUP_PATH)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--dt", type=float, default=1.0 / 120.0)
    parser.add_argument("--substeps", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--gravity-y", type=float, default=-9.81)
    parser.add_argument("--cup-center-x", type=float, default=0.50)
    parser.add_argument("--cup-bottom-y", type=float, default=0.55)
    parser.add_argument("--cup-center-z", type=float, default=0.50)
    parser.add_argument("--asset-scale", type=float, default=0.24)
    parser.add_argument("--voxel-pitch", type=float, default=0.07)
    parser.add_argument("--cup-density", type=float, default=650.0)
    parser.add_argument("--youngs-modulus", type=float, default=3.0e5)
    parser.add_argument("--poisson-ratio", type=float, default=0.35)
    parser.add_argument("--cup-damping-beta", type=float, default=0.08)
    parser.add_argument("--floor-y", type=float, default=0.0)
    parser.add_argument("--contact-radius", type=float, default=0.035)
    parser.add_argument("--contact-compliance", type=float, default=0.0)
    parser.add_argument("--contact-damping-beta", type=float, default=0.04)
    parser.add_argument("--grid-x", type=int, default=22)
    parser.add_argument("--grid-y", type=int, default=28)
    parser.add_argument("--grid-z", type=int, default=22)
    parser.add_argument("--max-particles-per-cell", type=int, default=192)
    parser.add_argument("--max-neighbors", type=int, default=512)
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
        "contact_radius",
    ):
        if getattr(args, name) <= 0.0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.poisson_ratio < 0.0 or args.poisson_ratio >= 0.49:
        raise ValueError("--poisson-ratio must be in [0, 0.49)")
    for name in ("cup_damping_beta", "contact_compliance", "contact_damping_beta"):
        if getattr(args, name) < 0.0:
            raise ValueError(f"--{name.replace('_', '-')} must be non-negative")
    if args.cup_bottom_y <= args.floor_y + args.contact_radius:
        raise ValueError("--cup-bottom-y must start above the floor contact radius")
    if min(args.grid_x, args.grid_y, args.grid_z) < 1:
        raise ValueError("grid dimensions must be positive")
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


def scaled_asset_bounds(path: Path, scale: float) -> np.ndarray:
    loaded = trimesh.load(path, process=False)
    if isinstance(loaded, trimesh.Scene):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            mesh = loaded.dump(concatenate=True)
    else:
        mesh = loaded
    return np.asarray(mesh.bounds, dtype=np.float64) * float(scale)


def build_scene(args: argparse.Namespace) -> BuiltAssetTetrahedralShellCupDropScene:
    local_bounds = scaled_asset_bounds(args.asset_path, args.asset_scale)
    translation = (
        args.cup_center_x - float(local_bounds[:, 0].mean()),
        args.cup_bottom_y - float(local_bounds[0, 1]),
        args.cup_center_z - float(local_bounds[:, 2].mean()),
    )
    cup_bounds = local_bounds + np.asarray(translation, dtype=np.float64)[None, :]
    box_max = (
        max(1.0, float(cup_bounds[1, 0]) + 0.20),
        max(float(cup_bounds[1, 1]) + 0.20, args.cup_bottom_y + 0.65),
        max(1.0, float(cup_bounds[1, 2]) + 0.20),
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
            grid_origin=(0.0, args.floor_y, 0.0),
        )
    )
    cup = scene.add_tetrahedral_shell_asset(
        path=str(args.asset_path),
        voxel_pitch=args.voxel_pitch,
        density=args.cup_density,
        youngs_modulus=args.youngs_modulus,
        poisson_ratio=args.poisson_ratio,
        damping_beta=args.cup_damping_beta,
        phase=CUP_PHASE,
        fix_bottom=False,
        transform=AssetTransform(translation=translation, scale=args.asset_scale),
        name="asset_tetrahedral_shell_drop_cup",
    )
    scene.add_static_box_collider(
        min_corner=(0.0, args.floor_y, 0.0),
        max_corner=box_max,
        particle_radius=args.contact_radius,
        compliance=args.contact_compliance,
        damping_beta=args.contact_damping_beta,
        name="floor_and_safety_bounds",
    )
    scene.build()

    if scene.state is None or scene.simulation is None or cup.range is None:
        raise RuntimeError("asset tetrahedral shell cup drop scene did not build")

    positions = scene.state.x.to_numpy()[: scene.particle_count()]
    initial_cup = positions[cup.range.start : cup.range.stop].copy()
    return BuiltAssetTetrahedralShellCupDropScene(
        scene=scene,
        cup_range=cup.range,
        initial_cup=initial_cup,
        cup_bounds=cup_bounds,
        floor_y=args.floor_y,
    )


def make_render_buffer(
    built: BuiltAssetTetrahedralShellCupDropScene,
) -> ParticleRangeRenderBuffer:
    if built.scene.state is None:
        raise RuntimeError("scene has no state")
    return ParticleRangeRenderBuffer(built.cup_range.count, built.scene.state)


def draw_scene(
    renderer: GGUIParticleRenderer,
    built: BuiltAssetTetrahedralShellCupDropScene,
    cup_buffer: ParticleRangeRenderBuffer,
    args: argparse.Namespace,
) -> None:
    cup_buffer.copy_from(built.cup_range.start, built.cup_range.count)
    renderer.begin_frame()
    renderer.draw_particle_field(
        cup_buffer.centers,
        built.cup_range.count,
        radius=args.contact_radius * 0.50,
        color=(0.86, 0.54, 0.22),
        opacity=0.62,
    )
    renderer.end_frame()
    renderer.show()


def run_windowed_simulation(
    renderer: GGUIParticleRenderer,
    args: argparse.Namespace,
    steps: int,
) -> BuiltAssetTetrahedralShellCupDropScene:
    built = build_scene(args)
    cup_buffer = make_render_buffer(built)

    def reset() -> None:
        nonlocal built, cup_buffer
        built = build_scene(args)
        cup_buffer = make_render_buffer(built)

    def step() -> None:
        built.scene.step()

    def draw() -> None:
        draw_scene(renderer, built, cup_buffer, args)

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
    built: BuiltAssetTetrahedralShellCupDropScene,
    args: argparse.Namespace,
    steps: int,
) -> None:
    scene = built.scene
    state = scene.state
    if state is None:
        raise RuntimeError("scene has no state")

    positions = state.x.to_numpy()[: state.count()]
    velocities = state.v.to_numpy()[: state.count()]
    cup_positions = positions[built.cup_range.start : built.cup_range.stop]
    cup_velocities = velocities[built.cup_range.start : built.cup_range.stop]
    cup_delta = cup_positions - built.initial_cup
    cup_displacement = np.sqrt((cup_delta * cup_delta).sum(axis=1))
    initial_min_y = float(built.initial_cup[:, 1].min())
    final_min_y = float(cup_positions[:, 1].min())
    final_max_y = float(cup_positions[:, 1].max())
    center_drop = float(built.initial_cup[:, 1].mean() - cup_positions[:, 1].mean())
    contact_stats = scene.contact_stats()
    floor_violation = max(0.0, args.floor_y + args.contact_radius - final_min_y)

    print("example asset_tetrahedral_shell_cup_drop_3d")
    print("backend cuda")
    print("cup_model asset_peeled_shell_tetrahedral_elastic_cup_3d")
    print("constraint_model tetrahedral_fem_strain_3d")
    print("collision_model static_box_floor_contact")
    print(f"asset_path {args.asset_path}")
    print(f"particles {state.count()}")
    print(f"cup_particles {built.cup_range.count}")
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
    print(f"contact_radius {args.contact_radius:.6e}")
    print(f"contact_compliance {args.contact_compliance:.6e}")
    print(f"contact_damping_beta {args.contact_damping_beta:.6e}")
    print(f"initial_cup_min_y {initial_min_y:.6f}")
    print(f"cup_min_y {final_min_y:.6f}")
    print(f"cup_max_y {final_max_y:.6f}")
    print(f"cup_center_drop {center_drop:.6f}")
    print(f"cup_max_displacement {float(cup_displacement.max()):.6e}")
    print(f"cup_mean_vy {float(cup_velocities[:, 1].mean()):.6f}")
    print(f"floor_violation {floor_violation:.6e}")
    print(f"max_static_contacts_seen {contact_stats['max_contacts_seen']}")
    print(f"static_contact_overflows {contact_stats['contact_overflows']}")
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
                title="XPBD Tetrahedral Shell Cup Drop 3D",
                camera_position=(1.05, 0.82, 1.10),
                camera_lookat=(0.50, 0.36, 0.50),
                particle_radius=args.contact_radius,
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
