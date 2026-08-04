"""Primitive collision generation for NVIDIA Warp."""

import warp as wp

from warp_xpbd.constraints.contact import ContactConstraints
from warp_xpbd.core.state import SimulationState


@wp.kernel
def _project_box(
    x: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=wp.float32),
    lower: wp.vec3,
    upper: wp.vec3,
):
    i = wp.tid()
    if inv_mass[i] > 0.0:
        p = x[i]
        x[i] = wp.vec3(
            wp.clamp(p[0], lower[0], upper[0]),
            wp.clamp(p[1], lower[1], upper[1]),
            wp.clamp(p[2], lower[2], upper[2]),
        )


@wp.kernel
def _generate_box_contacts(
    x: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=wp.float32),
    particle: wp.array(dtype=wp.int32),
    normal: wp.array(dtype=wp.vec3),
    offset: wp.array(dtype=wp.float32),
    compliances: wp.array(dtype=wp.float32),
    damping_betas: wp.array(dtype=wp.float32),
    lambdas: wp.array(dtype=wp.float32),
    contact_count: wp.array(dtype=wp.int32),
    overflow_count: wp.array(dtype=wp.int32),
    max_contacts: wp.int32,
    lower: wp.vec3,
    upper: wp.vec3,
    compliance: wp.float32,
    damping_beta: wp.float32,
):
    i = wp.tid()
    if inv_mass[i] > 0.0:
        p = x[i]
        # Emit every active halfspace. UPP's Jacobi averaging in
        # ContactConstraints resolves corners without concurrent x writes.
        depth = lower[0] - p[0]
        if depth > 0.0:
            slot = wp.atomic_add(contact_count, 0, 1)
            if slot < max_contacts:
                particle[slot] = i
                normal[slot] = wp.vec3(1.0, 0.0, 0.0)
                offset[slot] = lower[0]
                compliances[slot] = compliance
                damping_betas[slot] = damping_beta
                lambdas[slot] = 0.0
            else:
                wp.atomic_add(overflow_count, 0, 1)
        depth = p[0] - upper[0]
        if depth > 0.0:
            slot = wp.atomic_add(contact_count, 0, 1)
            if slot < max_contacts:
                particle[slot] = i
                normal[slot] = wp.vec3(-1.0, 0.0, 0.0)
                offset[slot] = -upper[0]
                compliances[slot] = compliance
                damping_betas[slot] = damping_beta
                lambdas[slot] = 0.0
            else:
                wp.atomic_add(overflow_count, 0, 1)
        depth = lower[1] - p[1]
        if depth > 0.0:
            slot = wp.atomic_add(contact_count, 0, 1)
            if slot < max_contacts:
                particle[slot] = i
                normal[slot] = wp.vec3(0.0, 1.0, 0.0)
                offset[slot] = lower[1]
                compliances[slot] = compliance
                damping_betas[slot] = damping_beta
                lambdas[slot] = 0.0
            else:
                wp.atomic_add(overflow_count, 0, 1)
        depth = p[1] - upper[1]
        if depth > 0.0:
            slot = wp.atomic_add(contact_count, 0, 1)
            if slot < max_contacts:
                particle[slot] = i
                normal[slot] = wp.vec3(0.0, -1.0, 0.0)
                offset[slot] = -upper[1]
                compliances[slot] = compliance
                damping_betas[slot] = damping_beta
                lambdas[slot] = 0.0
            else:
                wp.atomic_add(overflow_count, 0, 1)
        depth = lower[2] - p[2]
        if depth > 0.0:
            slot = wp.atomic_add(contact_count, 0, 1)
            if slot < max_contacts:
                particle[slot] = i
                normal[slot] = wp.vec3(0.0, 0.0, 1.0)
                offset[slot] = lower[2]
                compliances[slot] = compliance
                damping_betas[slot] = damping_beta
                lambdas[slot] = 0.0
            else:
                wp.atomic_add(overflow_count, 0, 1)
        depth = p[2] - upper[2]
        if depth > 0.0:
            slot = wp.atomic_add(contact_count, 0, 1)
            if slot < max_contacts:
                particle[slot] = i
                normal[slot] = wp.vec3(0.0, 0.0, -1.0)
                offset[slot] = -upper[2]
                compliances[slot] = compliance
                damping_betas[slot] = damping_beta
                lambdas[slot] = 0.0
            else:
                wp.atomic_add(overflow_count, 0, 1)


class BoxBoundary:
    def __init__(self, state: SimulationState):
        self.state = state

    def project(
        self,
        min_x: float,
        min_y: float,
        min_z: float,
        max_x: float,
        max_y: float,
        max_z: float,
        radius: float,
    ) -> None:
        wp.launch(
            _project_box,
            dim=self.state.particle_count,
            inputs=[
                self.state.x,
                self.state.inv_mass,
                wp.vec3(min_x + radius, min_y + radius, min_z + radius),
                wp.vec3(max_x - radius, max_y - radius, max_z - radius),
            ],
            device=self.state.device,
        )


class BoxContactGenerator:
    def __init__(self, state: SimulationState, contacts: ContactConstraints):
        self.state = state
        self.contacts = contacts

    def generate(
        self,
        min_x: float,
        min_y: float,
        min_z: float,
        max_x: float,
        max_y: float,
        max_z: float,
        radius: float,
        compliance: float,
        damping_beta: float,
    ) -> None:
        wp.launch(
            _generate_box_contacts,
            dim=self.state.particle_count,
            inputs=[
                self.state.x,
                self.state.inv_mass,
                self.contacts.particle,
                self.contacts.normal,
                self.contacts.offset,
                self.contacts.compliance,
                self.contacts.damping_beta,
                self.contacts.lambda_accum,
                self.contacts.contact_count,
                self.contacts.overflow_count,
                self.contacts.max_contacts,
                wp.vec3(min_x + radius, min_y + radius, min_z + radius),
                wp.vec3(max_x - radius, max_y - radius, max_z - radius),
                compliance,
                damping_beta,
            ],
            device=self.state.device,
        )
