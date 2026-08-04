"""Warp HashGrid particle-pair contact generation."""

import warp as wp

from warp_xpbd.collision.spatial_hash import SpatialHash3D
from warp_xpbd.constraints.pair_contact import ParticlePairContactConstraints
from warp_xpbd.core.state import SimulationState


@wp.kernel
def _generate_pair_contacts(
    grid: wp.uint64,
    x: wp.array(dtype=wp.vec3),
    phase: wp.array(dtype=wp.int32),
    body_id: wp.array(dtype=wp.int32),
    particle_i: wp.array(dtype=wp.int32),
    particle_j: wp.array(dtype=wp.int32),
    rest_distance_out: wp.array(dtype=wp.float32),
    compliance_out: wp.array(dtype=wp.float32),
    damping_out: wp.array(dtype=wp.float32),
    lambda_accum: wp.array(dtype=wp.float32),
    contact_count: wp.array(dtype=wp.int32),
    overflow_count: wp.array(dtype=wp.int32),
    max_contacts: wp.int32,
    phase_a: wp.int32,
    phase_b: wp.int32,
    rest_distance: wp.float32,
    compliance: wp.float32,
    damping_beta: wp.float32,
    ignore_same_body: wp.int32,
):
    i = wp.tid()
    if phase[i] == phase_a:
        query = wp.hash_grid_query(grid, x[i], rest_distance)
        for j in query:
            emit = phase[j] == phase_b
            if phase_a == phase_b and j <= i:
                emit = False
            if ignore_same_body != 0 and body_id[i] >= 0 and body_id[i] == body_id[j]:
                emit = False
            delta = x[i] - x[j]
            distance2 = wp.dot(delta, delta)
            if emit and distance2 < rest_distance * rest_distance and distance2 > 1.0e-10:
                slot = wp.atomic_add(contact_count, 0, 1)
                if slot < max_contacts:
                    particle_i[slot] = i
                    particle_j[slot] = j
                    rest_distance_out[slot] = rest_distance
                    compliance_out[slot] = compliance
                    damping_out[slot] = damping_beta
                    lambda_accum[slot] = 0.0
                else:
                    wp.atomic_add(overflow_count, 0, 1)


class ParticlePairContactGenerator:
    def __init__(
        self,
        state: SimulationState,
        grid: SpatialHash3D,
        contacts: ParticlePairContactConstraints,
    ):
        self.state = state
        self.grid = grid
        self.contacts = contacts

    def generate(
        self,
        phase_a: int,
        phase_b: int,
        radius_a: float,
        radius_b: float,
        compliance: float,
        damping_beta: float,
        ignore_same_body: int,
    ) -> None:
        wp.launch(
            _generate_pair_contacts,
            dim=self.state.particle_count,
            inputs=[
                self.grid.id, self.state.x, self.state.phase, self.state.body_id,
                self.contacts.particle_i, self.contacts.particle_j,
                self.contacts.rest_distance, self.contacts.compliance,
                self.contacts.damping_beta, self.contacts.lambda_accum,
                self.contacts.contact_count, self.contacts.overflow_count,
                self.contacts.max_contacts, phase_a, phase_b,
                radius_a + radius_b, compliance, damping_beta, ignore_same_body,
            ],
            device=self.state.device,
        )
