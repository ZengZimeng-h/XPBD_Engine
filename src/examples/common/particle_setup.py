"""Example-only particle and constraint initialization helpers."""

from __future__ import annotations

import numpy as np

from xpbd.constraints.distance import DistanceConstraints
from xpbd.core.state import SimulationState


def upload_particles(
    state: SimulationState,
    positions: np.ndarray,
    inv_masses: np.ndarray,
    phases: np.ndarray | None = None,
) -> None:
    """Upload example-generated particles into a generic SimulationState."""
    count = int(len(positions))
    if count > state.max_particles:
        raise ValueError("too many particles for SimulationState capacity")
    if len(inv_masses) != count:
        raise ValueError("inv_masses must match positions")

    full_positions = np.zeros((state.max_particles, 3), dtype=np.float32)
    full_velocities = np.zeros((state.max_particles, 3), dtype=np.float32)
    full_inv_masses = np.zeros(state.max_particles, dtype=np.float32)
    full_phases = np.zeros(state.max_particles, dtype=np.int32)

    full_positions[:count] = np.asarray(positions, dtype=np.float32)
    full_inv_masses[:count] = np.asarray(inv_masses, dtype=np.float32)
    if phases is not None:
        if len(phases) != count:
            raise ValueError("phases must match positions")
        full_phases[:count] = np.asarray(phases, dtype=np.int32)

    state.particle_count[None] = count
    state.x.from_numpy(full_positions)
    state.x_prev.from_numpy(full_positions)
    state.v.from_numpy(full_velocities)
    state.inv_mass.from_numpy(full_inv_masses)
    state.phase.from_numpy(full_phases)


def upload_distance_constraints(
    constraints: DistanceConstraints,
    particle_i: np.ndarray,
    particle_j: np.ndarray,
    rest_lengths: np.ndarray,
    compliances: np.ndarray,
    colors: np.ndarray | None = None,
) -> None:
    """Upload example-generated distance constraints into the generic buffer."""
    count = int(len(particle_i))
    if count > constraints.max_constraints:
        raise ValueError("too many constraints for DistanceConstraints capacity")
    if len(particle_j) != count or len(rest_lengths) != count or len(compliances) != count:
        raise ValueError("distance constraint arrays must have matching lengths")

    full_i = np.zeros(constraints.max_constraints, dtype=np.int32)
    full_j = np.zeros(constraints.max_constraints, dtype=np.int32)
    full_color = np.zeros(constraints.max_constraints, dtype=np.int32)
    full_rest = np.zeros(constraints.max_constraints, dtype=np.float32)
    full_compliance = np.zeros(constraints.max_constraints, dtype=np.float32)
    full_lambda = np.zeros(constraints.max_constraints, dtype=np.float32)

    full_i[:count] = np.asarray(particle_i, dtype=np.int32)
    full_j[:count] = np.asarray(particle_j, dtype=np.int32)
    full_rest[:count] = np.asarray(rest_lengths, dtype=np.float32)
    full_compliance[:count] = np.asarray(compliances, dtype=np.float32)
    if colors is None:
        full_color[:count] = np.arange(count, dtype=np.int32) % constraints.color_count
    else:
        if len(colors) != count:
            raise ValueError("colors must match constraints")
        full_color[:count] = np.asarray(colors, dtype=np.int32)

    constraints.constraint_count[None] = count
    constraints.particle_i.from_numpy(full_i)
    constraints.particle_j.from_numpy(full_j)
    constraints.color.from_numpy(full_color)
    constraints.rest_length.from_numpy(full_rest)
    constraints.compliance.from_numpy(full_compliance)
    constraints.lambda_accum.from_numpy(full_lambda)


def setup_chain_particles(
    state: SimulationState,
    particle_count: int,
    start: tuple[float, float, float],
    spacing: float,
    particle_mass: float,
    fix_first: bool = True,
) -> None:
    positions = np.zeros((particle_count, 3), dtype=np.float32)
    positions[:, 0] = start[0] + spacing * np.arange(particle_count, dtype=np.float32)
    positions[:, 1] = start[1]
    positions[:, 2] = start[2]
    inv_masses = np.full(particle_count, 1.0 / particle_mass, dtype=np.float32)
    if fix_first:
        inv_masses[0] = 0.0
    upload_particles(state, positions, inv_masses)


def setup_chain_distance_constraints(
    constraints: DistanceConstraints,
    particle_count: int,
    spacing: float,
    compliance: float,
) -> None:
    count = max(0, particle_count - 1)
    particle_i = np.arange(count, dtype=np.int32)
    particle_j = particle_i + 1
    rest_lengths = np.full(count, spacing, dtype=np.float32)
    compliances = np.full(count, compliance, dtype=np.float32)
    colors = np.arange(count, dtype=np.int32) % constraints.color_count
    upload_distance_constraints(
        constraints,
        particle_i,
        particle_j,
        rest_lengths,
        compliances,
        colors,
    )


def setup_lattice_particles(
    state: SimulationState,
    shape: tuple[int, int, int],
    origin: tuple[float, float, float],
    spacing: float,
    particle_mass: float,
) -> None:
    nx, ny, nz = shape
    count = nx * ny * nz
    positions = np.zeros((count, 3), dtype=np.float32)
    index = 0
    for iz in range(nz):
        for iy in range(ny):
            for ix in range(nx):
                positions[index] = (
                    origin[0] + spacing * ix,
                    origin[1] + spacing * iy,
                    origin[2] + spacing * iz,
                )
                index += 1

    inv_masses = np.full(count, 1.0 / particle_mass, dtype=np.float32)
    upload_particles(state, positions, inv_masses)


def setup_segment_particles(
    state: SimulationState,
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    particle_mass: float,
    fix_first: bool = True,
) -> None:
    positions = np.asarray([p0, p1], dtype=np.float32)
    inv_masses = np.full(2, 1.0 / particle_mass, dtype=np.float32)
    if fix_first:
        inv_masses[0] = 0.0
    upload_particles(state, positions, inv_masses)

