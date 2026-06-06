"""Run a particle-box XPBD contact example on CUDA."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from examples.common.particle_setup import setup_lattice_particles
from xpbd.collision.primitive import BoxContactGenerator
from xpbd.constraints.contact import ContactConstraints
from xpbd.core.integrator import ParticleIntegrator
from xpbd.core.runtime import init_taichi_cuda
from xpbd.core.state import SimulationState


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--dt", type=float, default=1.0 / 120.0)
    parser.add_argument("--substeps", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--particle-radius", type=float, default=0.05)
    parser.add_argument("--contact-compliance", type=float, default=0.0)
    parser.add_argument("--contact-damping-beta", type=float, default=0.0)
    parser.add_argument("--gravity-y", type=float, default=-9.81)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.steps < 0:
        raise ValueError("--steps must be non-negative")
    if args.dt <= 0.0:
        raise ValueError("--dt must be positive")
    if args.substeps < 1:
        raise ValueError("--substeps must be at least 1")
    if args.iterations < 1:
        raise ValueError("--iterations must be at least 1")
    if args.particle_radius <= 0.0:
        raise ValueError("--particle-radius must be positive")
    if args.contact_compliance < 0.0:
        raise ValueError("--contact-compliance must be non-negative")
    if args.contact_damping_beta < 0.0:
        raise ValueError("--contact-damping-beta must be non-negative")


def main() -> None:
    args = parse_args()
    validate_args(args)
    init_taichi_cuda()

    state = SimulationState(max_particles=1)
    setup_lattice_particles(
        state,
        (1, 1, 1),
        (0.5, 0.8, 0.5),
        1.0,
        1.0,
    )

    contacts = ContactConstraints(max_contacts=6, state=state)
    generator = BoxContactGenerator(state=state, contacts=contacts)
    integrator = ParticleIntegrator(state)

    sub_dt = args.dt / args.substeps
    max_contacts_seen = 0
    max_penetration_seen = 0.0

    for _ in range(args.steps):
        for _ in range(args.substeps):
            integrator.predict_positions(sub_dt, args.gravity_y)
            for _ in range(args.iterations):
                contacts.clear()
                generator.generate(
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                    1.0,
                    1.0,
                    args.particle_radius,
                    args.contact_compliance,
                    args.contact_damping_beta,
                )
                max_contacts_seen = max(max_contacts_seen, contacts.count())
                max_penetration_seen = max(
                    max_penetration_seen,
                    float(contacts.max_violation()),
                )
                contacts.solve(sub_dt)
            integrator.update_velocities(sub_dt)

    positions = state.x.to_numpy()[: state.count()]
    velocities = state.v.to_numpy()[: state.count()]
    min_y = float(positions[:, 1].min())
    bottom_violation = max(0.0, args.particle_radius - min_y)

    print("example contact_box_3d")
    print("backend cuda")
    print(f"particles {state.count()}")
    print(f"steps {args.steps}")
    print(f"iterations {args.iterations}")
    print(f"substeps {args.substeps}")
    print(f"particle_radius {args.particle_radius}")
    print(f"contact_compliance {args.contact_compliance}")
    print(f"contact_damping_beta {args.contact_damping_beta}")
    print(f"max_contacts_seen {max_contacts_seen}")
    print(f"contact_overflows {contacts.overflows()}")
    print(f"max_penetration_seen {max_penetration_seen:.9e}")
    print(f"min_y {min_y:.9f}")
    print(f"bottom_violation {bottom_violation:.9e}")
    print(f"vy {float(velocities[0, 1]):.9f}")


if __name__ == "__main__":
    main()
