"""Run a small CUDA XPBD/PBF fluid block inside a static box."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from xpbd.core.config import SolverConfig
from xpbd.core.runtime import init_taichi_cuda
from xpbd.scene import Scene, SceneConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=5)
    parser.add_argument("--ny", type=int, default=5)
    parser.add_argument("--nz", type=int, default=5)
    parser.add_argument("--spacing", type=float, default=0.08)
    parser.add_argument("--particle-radius", type=float, default=0.035)
    parser.add_argument("--particle-mass", type=float, default=1.0)
    parser.add_argument("--kernel-radius", type=float, default=0.16)
    parser.add_argument("--density-compliance", type=float, default=1.0e-8)
    parser.add_argument("--density-damping-beta", type=float, default=0.0)
    parser.add_argument("--artificial-pressure-k", type=float, default=1.0e-5)
    parser.add_argument("--artificial-pressure-delta-q", type=float, default=0.1)
    parser.add_argument("--contact-compliance", type=float, default=0.0)
    parser.add_argument("--contact-damping-beta", type=float, default=0.0)
    parser.add_argument("--dt", type=float, default=1.0 / 120.0)
    parser.add_argument("--substeps", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--gravity-y", type=float, default=-9.81)
    parser.add_argument("--grid-x", type=int, default=8)
    parser.add_argument("--grid-y", type=int, default=8)
    parser.add_argument("--grid-z", type=int, default=8)
    parser.add_argument("--max-particles-per-cell", type=int, default=16)
    parser.add_argument("--max-neighbors", type=int, default=96)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.nx < 1 or args.ny < 1 or args.nz < 1:
        raise ValueError("lattice dimensions must be positive")
    if args.spacing <= 0.0:
        raise ValueError("--spacing must be positive")
    if args.particle_radius <= 0.0:
        raise ValueError("--particle-radius must be positive")
    if args.particle_mass <= 0.0:
        raise ValueError("--particle-mass must be positive")
    if args.kernel_radius <= 0.0:
        raise ValueError("--kernel-radius must be positive")
    if args.density_compliance < 0.0:
        raise ValueError("--density-compliance must be non-negative")
    if args.density_damping_beta < 0.0:
        raise ValueError("--density-damping-beta must be non-negative")
    if args.artificial_pressure_k < 0.0:
        raise ValueError("--artificial-pressure-k must be non-negative")
    if args.artificial_pressure_delta_q <= 0.0:
        raise ValueError("--artificial-pressure-delta-q must be positive")
    if args.contact_compliance < 0.0:
        raise ValueError("--contact-compliance must be non-negative")
    if args.contact_damping_beta < 0.0:
        raise ValueError("--contact-damping-beta must be non-negative")
    if args.dt <= 0.0:
        raise ValueError("--dt must be positive")
    if args.substeps < 1:
        raise ValueError("--substeps must be at least 1")
    if args.iterations < 1:
        raise ValueError("--iterations must be at least 1")
    if args.steps < 0:
        raise ValueError("--steps must be non-negative")
    if args.max_particles_per_cell < 1:
        raise ValueError("--max-particles-per-cell must be positive")
    if args.max_neighbors < 1:
        raise ValueError("--max-neighbors must be positive")


def main() -> None:
    args = parse_args()
    validate_args(args)
    init_taichi_cuda()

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
        )
    )
    scene.add_fluid_block(
        shape=(args.nx, args.ny, args.nz),
        origin=(0.3, 0.45, 0.3),
        spacing=args.spacing,
        particle_mass=args.particle_mass,
        particle_radius=args.particle_radius,
        kernel_radius=args.kernel_radius,
        density_compliance=args.density_compliance,
        density_damping_beta=args.density_damping_beta,
        artificial_pressure_k=args.artificial_pressure_k,
        artificial_pressure_delta_q=args.artificial_pressure_delta_q,
        name="fluid_block",
    )
    scene.add_static_box_collider(
        min_corner=(0.0, 0.0, 0.0),
        max_corner=(1.0, 1.0, 1.0),
        particle_radius=args.particle_radius,
        compliance=args.contact_compliance,
        damping_beta=args.contact_damping_beta,
    )
    scene.build()

    simulation = scene.simulation
    state = scene.state
    if (
        simulation is None
        or state is None
        or simulation.density is None
        or simulation.fluid_params is None
    ):
        raise RuntimeError("fluid box scene did not build a fluid simulation")
    rest_density = simulation.fluid_params.rest_density

    for _ in range(args.steps):
        scene.step()

    density_stats = scene.density_error_stats()
    contact_stats = scene.contact_stats()
    spatial_stats = scene.spatial_hash_stats()

    positions = state.x.to_numpy()[: state.count()]

    print("example fluid_box_3d")
    print("backend cuda")
    print(f"particles {state.count()}")
    print(f"steps {args.steps}")
    print(f"iterations {args.iterations}")
    print(f"substeps {args.substeps}")
    print(f"density_damping_beta {args.density_damping_beta:.6e}")
    print(f"artificial_pressure_k {args.artificial_pressure_k:.6e}")
    print(f"artificial_pressure_delta_q {args.artificial_pressure_delta_q:.6e}")
    print(f"contact_damping_beta {args.contact_damping_beta:.6e}")
    print(f"rest_density {rest_density:.6f}")
    print(f"avg_density {density_stats['avg_density']:.6f}")
    print(f"avg_density_error {density_stats['avg_density_error']:.6e}")
    print(f"max_density_error {density_stats['max_density_error']:.6e}")
    print(f"avg_density_violation {density_stats['avg_density_violation']:.6e}")
    print(f"max_density_violation {density_stats['max_density_violation']:.6e}")
    print(f"min_y {float(positions[:, 1].min()):.6f}")
    print(f"max_y {float(positions[:, 1].max()):.6f}")
    print(f"cell_overflows {spatial_stats['cell_overflows']}")
    print(f"neighbor_overflows {spatial_stats['neighbor_overflows']}")
    print(f"max_contacts_seen {contact_stats['max_contacts_seen']}")
    print(f"contact_overflows {contact_stats['contact_overflows']}")


if __name__ == "__main__":
    main()
