"""Primitive collision generators and simple position constraints."""

import taichi as ti

from xpbd.core.state import SimulationState
from xpbd.constraints.contact import ContactConstraints


@ti.data_oriented
class BoxBoundary:
    """Hard particle-box projection used as a temporary contact constraint.

    This is a simple inequality projection for early fluid tests. The full
    contact module will later replace it with XPBD contact constraints.
    """

    def __init__(self, state: SimulationState):
        self.state = state

    @ti.kernel
    def project(
        self,
        min_x: ti.f32,
        min_y: ti.f32,
        min_z: ti.f32,
        max_x: ti.f32,
        max_y: ti.f32,
        max_z: ti.f32,
        radius: ti.f32,
    ):
        n = self.state.particle_count[None]
        lower = ti.Vector([min_x + radius, min_y + radius, min_z + radius])
        upper = ti.Vector([max_x - radius, max_y - radius, max_z - radius])

        for i in range(self.state.max_particles):
            if i < n and self.state.inv_mass[i] > 0.0:
                p = self.state.x[i]
                p[0] = ti.min(ti.max(p[0], lower[0]), upper[0])
                p[1] = ti.min(ti.max(p[1], lower[1]), upper[1])
                p[2] = ti.min(ti.max(p[2], lower[2]), upper[2])
                self.state.x[i] = p


@ti.data_oriented
class BoxContactGenerator:
    """Generate particle contacts against the six inner walls of a box.

    To avoid parallel CUDA writes from multiple contacts on the same particle,
    this generator emits only the deepest wall contact per particle. Repeated
    solver iterations then resolve corner cases one contact at a time.
    """

    def __init__(self, state: SimulationState, contacts: ContactConstraints):
        self.state = state
        self.contacts = contacts

    @ti.func
    def _add_contact(
        self,
        particle: ti.i32,
        normal: ti.template(),
        offset: ti.f32,
        compliance: ti.f32,
        damping_beta: ti.f32,
    ):
        slot = ti.atomic_add(self.contacts.contact_count[None], 1)
        if slot < self.contacts.max_contacts:
            self.contacts.particle[slot] = particle
            self.contacts.normal[slot] = normal
            self.contacts.offset[slot] = offset
            self.contacts.compliance[slot] = compliance
            self.contacts.damping_beta[slot] = damping_beta
            self.contacts.lambda_accum[slot] = 0.0
        else:
            ti.atomic_add(self.contacts.overflow_count[None], 1)

    @ti.kernel
    def generate(
        self,
        min_x: ti.f32,
        min_y: ti.f32,
        min_z: ti.f32,
        max_x: ti.f32,
        max_y: ti.f32,
        max_z: ti.f32,
        radius: ti.f32,
        compliance: ti.f32,
        damping_beta: ti.f32,
    ):
        n = self.state.particle_count[None]
        lower = ti.Vector([min_x + radius, min_y + radius, min_z + radius])
        upper = ti.Vector([max_x - radius, max_y - radius, max_z - radius])

        for i in range(self.state.max_particles):
            if i < n and self.state.inv_mass[i] > 0.0:
                p = self.state.x[i]
                best_depth = 0.0
                best_normal = ti.Vector([0.0, 0.0, 0.0])
                best_offset = 0.0

                depth = lower[0] - p[0]
                if depth > best_depth:
                    best_depth = depth
                    best_normal = ti.Vector([1.0, 0.0, 0.0])
                    best_offset = lower[0]

                depth = p[0] - upper[0]
                if depth > best_depth:
                    best_depth = depth
                    best_normal = ti.Vector([-1.0, 0.0, 0.0])
                    best_offset = -upper[0]

                depth = lower[1] - p[1]
                if depth > best_depth:
                    best_depth = depth
                    best_normal = ti.Vector([0.0, 1.0, 0.0])
                    best_offset = lower[1]

                depth = p[1] - upper[1]
                if depth > best_depth:
                    best_depth = depth
                    best_normal = ti.Vector([0.0, -1.0, 0.0])
                    best_offset = -upper[1]

                depth = lower[2] - p[2]
                if depth > best_depth:
                    best_depth = depth
                    best_normal = ti.Vector([0.0, 0.0, 1.0])
                    best_offset = lower[2]

                depth = p[2] - upper[2]
                if depth > best_depth:
                    best_depth = depth
                    best_normal = ti.Vector([0.0, 0.0, -1.0])
                    best_offset = -upper[2]

                if best_depth > 0.0:
                    self._add_contact(i, best_normal, best_offset, compliance, damping_beta)
