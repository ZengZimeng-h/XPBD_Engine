"""Run a small CUDA XPBD/PBF fluid block inside a static box."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from xpbd.collision.primitive import BoxContactGenerator
from xpbd.collision.spatial_hash import SpatialHash3D
from xpbd.constraints.contact import ContactConstraints
from xpbd.constraints.density import FluidDensityConstraints
from xpbd.core.integrator import ParticleIntegrator
from xpbd.core.runtime import init_taichi_cuda
from xpbd.core.state import SimulationState
from examples.common.particle_setup import setup_lattice_particles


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
    parser.add_argument("--contact-compliance", type=float, default=0.0)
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
    if args.contact_compliance < 0.0:
        raise ValueError("--contact-compliance must be non-negative")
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


def rebuild_neighbors(
    grid: SpatialHash3D,
    cell_size: float,
    search_radius: float,
) -> None:
    grid.clear()
    grid.build(0.0, 0.0, 0.0, cell_size)
    grid.find_neighbors(0.0, 0.0, 0.0, cell_size, search_radius)


def solve_box_contacts(
    contacts: ContactConstraints,
    generator: BoxContactGenerator,
    dt: float,
    particle_radius: float,
    compliance: float,
) -> tuple[int, int]:
    contacts.clear()
    generator.generate(
        0.0,
        0.0,
        0.0,
        1.0,
        1.0,
        1.0,
        particle_radius,
        compliance,
    )
    contact_count = contacts.count()
    overflow_count = contacts.overflows()
    contacts.solve(dt)
    return contact_count, overflow_count


def main() -> None:
    args = parse_args()
    validate_args(args)
    init_taichi_cuda()

    particle_count = args.nx * args.ny * args.nz
    state = SimulationState(max_particles=particle_count)
    setup_lattice_particles(
        state,
        (args.nx, args.ny, args.nz),
        (0.3, 0.45, 0.3),
        args.spacing,
        args.particle_mass,
    )

    grid = SpatialHash3D(
        state=state,
        grid_shape=(args.grid_x, args.grid_y, args.grid_z),
        max_particles_per_cell=args.max_particles_per_cell,
        max_neighbors_per_particle=args.max_neighbors,
    )
    density = FluidDensityConstraints(state=state, grid=grid)
    integrator = ParticleIntegrator(state)
    contacts = ContactConstraints(max_contacts=particle_count * 6, state=state)
    contact_generator = BoxContactGenerator(state=state, contacts=contacts)

    rebuild_neighbors(grid, args.kernel_radius, args.kernel_radius)
    density.compute_densities(args.particle_mass, args.kernel_radius)
    initial_density = density.density.to_numpy()[: state.count()]
    rest_density = float(initial_density.mean())

    sub_dt = args.dt / args.substeps
    max_contacts_seen = 0
    max_contact_overflows = 0
    for _ in range(args.steps):
        for _ in range(args.substeps):
            integrator.predict_positions(sub_dt, args.gravity_y)
            density.reset_lambdas()
            contact_count, contact_overflows = solve_box_contacts(
                contacts,
                contact_generator,
                sub_dt,
                args.particle_radius,
                args.contact_compliance,
            )
            max_contacts_seen = max(max_contacts_seen, contact_count)
            max_contact_overflows = max(max_contact_overflows, contact_overflows)

            for _ in range(args.iterations):
                rebuild_neighbors(grid, args.kernel_radius, args.kernel_radius)
                density.compute_lambdas(
                    sub_dt,
                    rest_density,
                    args.particle_mass,
                    args.kernel_radius,
                    args.density_compliance,
                )
                density.compute_position_deltas(
                    rest_density,
                    args.particle_mass,
                    args.kernel_radius,
                )
                density.apply_position_deltas()
                contact_count, contact_overflows = solve_box_contacts(
                    contacts,
                    contact_generator,
                    sub_dt,
                    args.particle_radius,
                    args.contact_compliance,
                )
                max_contacts_seen = max(max_contacts_seen, contact_count)
                max_contact_overflows = max(max_contact_overflows, contact_overflows)

            integrator.update_velocities(sub_dt)

    rebuild_neighbors(grid, args.kernel_radius, args.kernel_radius)
    density.compute_densities(args.particle_mass, args.kernel_radius)

    positions = state.x.to_numpy()[: state.count()]
    densities = density.density.to_numpy()[: state.count()]
    density_ratio_error = densities / rest_density - 1.0
    density_errors = abs(density_ratio_error)
    density_violations = density_ratio_error.clip(min=0.0)

    print("example fluid_box_3d")
    print("backend cuda")
    print(f"particles {state.count()}")
    print(f"steps {args.steps}")
    print(f"iterations {args.iterations}")
    print(f"substeps {args.substeps}")
    print(f"rest_density {rest_density:.6f}")
    print(f"avg_density {float(densities.mean()):.6f}")
    print(f"avg_density_error {float(density_errors.mean()):.6e}")
    print(f"max_density_error {float(density_errors.max()):.6e}")
    print(f"avg_density_violation {float(density_violations.mean()):.6e}")
    print(f"max_density_violation {float(density_violations.max()):.6e}")
    print(f"min_y {float(positions[:, 1].min()):.6f}")
    print(f"max_y {float(positions[:, 1].max()):.6f}")
    print(f"cell_overflows {grid.cell_overflows()}")
    print(f"neighbor_overflows {grid.neighbor_overflows()}")
    print(f"max_contacts_seen {max_contacts_seen}")
    print(f"contact_overflows {max_contact_overflows}")


if __name__ == "__main__":
    main()
