"""Unilateral particle-halfspace XPBD contacts in NVIDIA Warp."""

from __future__ import annotations

import warp as wp

from warp_xpbd.core.state import SimulationState


@wp.kernel
def _solve_contacts(
    x: wp.array(dtype=wp.vec3),
    x_prev: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=wp.float32),
    particle: wp.array(dtype=wp.int32),
    normal: wp.array(dtype=wp.vec3),
    offset: wp.array(dtype=wp.float32),
    compliance: wp.array(dtype=wp.float32),
    damping_beta: wp.array(dtype=wp.float32),
    lambda_accum: wp.array(dtype=wp.float32),
    position_delta: wp.array(dtype=wp.vec3),
    position_delta_count: wp.array(dtype=wp.int32),
    dt: wp.float32,
):
    c = wp.tid()
    i = particle[c]
    w = inv_mass[i]
    alpha_tilde = compliance[c] / (dt * dt)
    beta_tilde = dt * dt * damping_beta[c]
    gamma = alpha_tilde * beta_tilde / dt
    constraint_value = wp.dot(normal[c], x[i]) - offset[c]
    grad_dot_dx = wp.dot(normal[c], x[i] - x_prev[i])
    denominator = (1.0 + gamma) * w + alpha_tilde
    if denominator > 0.0:
        delta_lambda = (
            -constraint_value
            - alpha_tilde * lambda_accum[c]
            - gamma * grad_dot_dx
        ) / denominator
        lambda_old = lambda_accum[c]
        lambda_new = wp.max(lambda_old + delta_lambda, 0.0)
        wp.atomic_add(
            position_delta,
            i,
            w * normal[c] * (lambda_new - lambda_old),
        )
        wp.atomic_add(position_delta_count, i, 1)
        lambda_accum[c] = lambda_new


@wp.kernel
def _clear_contact_deltas(
    position_delta: wp.array(dtype=wp.vec3),
    position_delta_count: wp.array(dtype=wp.int32),
):
    i = wp.tid()
    position_delta[i] = wp.vec3(0.0)
    position_delta_count[i] = 0


@wp.kernel
def _apply_contact_deltas(
    x: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=wp.float32),
    position_delta: wp.array(dtype=wp.vec3),
    position_delta_count: wp.array(dtype=wp.int32),
):
    i = wp.tid()
    if inv_mass[i] > 0.0 and position_delta_count[i] > 0:
        # UPP Sec. 3 constraint averaging, omega=1. Multiple simultaneous
        # wall/collider contacts therefore have one race-free particle write.
        x[i] += position_delta[i] / float(position_delta_count[i])


@wp.kernel
def _max_contact_violation(
    x: wp.array(dtype=wp.vec3),
    particle: wp.array(dtype=wp.int32),
    normal: wp.array(dtype=wp.vec3),
    offset: wp.array(dtype=wp.float32),
    result: wp.array(dtype=wp.float32),
):
    c = wp.tid()
    violation = -(wp.dot(normal[c], x[particle[c]]) - offset[c])
    wp.atomic_max(result, 0, violation)


class ContactConstraints:
    def __init__(self, max_contacts: int, state: SimulationState):
        if max_contacts < 1:
            raise ValueError("max_contacts must be at least 1")
        self.max_contacts = int(max_contacts)
        self.state = state
        device = state.device
        self.contact_count = wp.zeros(1, dtype=wp.int32, device=device)
        self.particle = wp.zeros(max_contacts, dtype=wp.int32, device=device)
        self.normal = wp.zeros(max_contacts, dtype=wp.vec3, device=device)
        self.offset = wp.zeros(max_contacts, dtype=wp.float32, device=device)
        self.compliance = wp.zeros(max_contacts, dtype=wp.float32, device=device)
        self.damping_beta = wp.zeros(max_contacts, dtype=wp.float32, device=device)
        self.lambda_accum = wp.zeros(max_contacts, dtype=wp.float32, device=device)
        self.overflow_count = wp.zeros(1, dtype=wp.int32, device=device)
        self.position_delta = wp.zeros(
            state.max_particles, dtype=wp.vec3, device=device
        )
        self.position_delta_count = wp.zeros(
            state.max_particles, dtype=wp.int32, device=device
        )
        self._violation = wp.zeros(1, dtype=wp.float32, device=device)

    def clear(self) -> None:
        self.contact_count.zero_()
        self.overflow_count.zero_()
        self.lambda_accum.zero_()

    def solve(self, dt: float) -> None:
        count = self.count()
        if count:
            wp.launch(
                _clear_contact_deltas,
                dim=self.state.particle_count,
                inputs=[self.position_delta, self.position_delta_count],
                device=self.state.device,
            )
            wp.launch(
                _solve_contacts,
                dim=count,
                inputs=[
                    self.state.x,
                    self.state.x_prev,
                    self.state.inv_mass,
                    self.particle,
                    self.normal,
                    self.offset,
                    self.compliance,
                    self.damping_beta,
                    self.lambda_accum,
                    self.position_delta,
                    self.position_delta_count,
                    dt,
                ],
                device=self.state.device,
            )
            wp.launch(
                _apply_contact_deltas,
                dim=self.state.particle_count,
                inputs=[
                    self.state.x,
                    self.state.inv_mass,
                    self.position_delta,
                    self.position_delta_count,
                ],
                device=self.state.device,
            )

    def max_violation(self) -> float:
        self._violation.zero_()
        count = self.count()
        if count:
            wp.launch(
                _max_contact_violation,
                dim=count,
                inputs=[
                    self.state.x,
                    self.particle,
                    self.normal,
                    self.offset,
                    self._violation,
                ],
                device=self.state.device,
            )
        return float(self._violation.numpy()[0])

    def count(self) -> int:
        return min(int(self.contact_count.numpy()[0]), self.max_contacts)

    def overflows(self) -> int:
        return int(self.overflow_count.numpy()[0])
