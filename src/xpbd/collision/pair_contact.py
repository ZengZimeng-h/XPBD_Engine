"""Spatial-hash particle-pair contact generation."""

import taichi as ti

from xpbd.collision.spatial_hash import SpatialHash3D
from xpbd.constraints.pair_contact import ParticlePairContactConstraints
from xpbd.core.state import SimulationState


@ti.data_oriented
class ParticlePairContactGenerator:
    """Generate radius contacts between two particle phases."""

    def __init__(
        self,
        state: SimulationState,
        grid: SpatialHash3D,
        contacts: ParticlePairContactConstraints,
    ):
        self.state = state
        self.grid = grid
        self.contacts = contacts

    @ti.func
    def _add_contact(
        self,
        particle_i: ti.i32,
        particle_j: ti.i32,
        rest_distance: ti.f32,
        compliance: ti.f32,
        damping_beta: ti.f32,
    ):
        slot = ti.atomic_add(self.contacts.contact_count[None], 1)
        if slot < self.contacts.max_contacts:
            self.contacts.particle_i[slot] = particle_i
            self.contacts.particle_j[slot] = particle_j
            self.contacts.rest_distance[slot] = rest_distance
            self.contacts.compliance[slot] = compliance
            self.contacts.damping_beta[slot] = damping_beta
            self.contacts.lambda_accum[slot] = 0.0
        else:
            ti.atomic_add(self.contacts.overflow_count[None], 1)

    @ti.kernel
    def generate(
        self,
        phase_a: ti.i32,
        phase_b: ti.i32,
        radius_a: ti.f32,
        radius_b: ti.f32,
        compliance: ti.f32,
        damping_beta: ti.f32,
        ignore_same_body: ti.i32,
    ):
        n = self.state.particle_count[None]
        rest_distance = radius_a + radius_b
        rest_distance2 = rest_distance * rest_distance
        eps = 1.0e-10

        for i in range(self.state.max_particles):
            if i < n and self.state.phase[i] == phase_a:
                cx, cy, cz = self.grid._cell_coord(
                    self.state.x[i],
                    self.grid.origin[None],
                    self.grid.cell_size[None],
                )
                for dz in range(-1, 2):
                    for dy in range(-1, 2):
                        for dx in range(-1, 2):
                            nx = cx + dx
                            ny = cy + dy
                            nz = cz + dz
                            if self.grid._is_valid_cell(nx, ny, nz) == 1:
                                cell = self.grid._cell_index(nx, ny, nz)
                                start = self.grid.cell_starts[cell]
                                end = start + self.grid.cell_sizes[cell]
                                for cursor in range(start, end):
                                    j = self.grid.reordered_indices[cursor]
                                    if j >= 0 and self.state.phase[j] == phase_b:
                                        emit = 1
                                        if phase_a == phase_b and j <= i:
                                            emit = 0
                                        if (
                                            ignore_same_body != 0
                                            and self.state.body_id[i] >= 0
                                            and self.state.body_id[i] == self.state.body_id[j]
                                        ):
                                            emit = 0

                                        delta = self.state.x[i] - self.state.x[j]
                                        distance2 = delta.dot(delta)
                                        if emit == 1 and distance2 < rest_distance2 and distance2 > eps:
                                            self._add_contact(i, j, rest_distance, compliance, damping_beta)
