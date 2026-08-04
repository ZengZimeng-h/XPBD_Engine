"""Jacobi-averaged unilateral particle-pair contacts in Warp."""

import warp as wp

from warp_xpbd.core.state import SimulationState


@wp.kernel
def _clear_pair_deltas(
    delta: wp.array(dtype=wp.vec3), count: wp.array(dtype=wp.int32)
):
    i = wp.tid()
    delta[i] = wp.vec3(0.0)
    count[i] = 0


@wp.kernel
def _accumulate_pair_contacts(
    x: wp.array(dtype=wp.vec3),
    x_prev: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=wp.float32),
    particle_i: wp.array(dtype=wp.int32),
    particle_j: wp.array(dtype=wp.int32),
    rest_distance: wp.array(dtype=wp.float32),
    compliance: wp.array(dtype=wp.float32),
    damping_beta: wp.array(dtype=wp.float32),
    lambda_accum: wp.array(dtype=wp.float32),
    position_delta: wp.array(dtype=wp.vec3),
    position_delta_count: wp.array(dtype=wp.int32),
    dt: wp.float32,
):
    c = wp.tid()
    i = particle_i[c]
    j = particle_j[c]
    delta = x[i] - x[j]
    length2 = wp.dot(delta, delta)
    if length2 > 1.0e-8:
        length = wp.sqrt(length2)
        normal = delta / length
        wi = inv_mass[i]
        wj = inv_mass[j]
        alpha_tilde = compliance[c] / (dt * dt)
        gamma = alpha_tilde * (dt * dt * damping_beta[c]) / dt
        grad_dot_dx = wp.dot(normal, (x[i] - x_prev[i]) - (x[j] - x_prev[j]))
        denominator = (1.0 + gamma) * (wi + wj) + alpha_tilde
        if denominator > 0.0:
            dl = (
                -(length - rest_distance[c])
                - alpha_tilde * lambda_accum[c]
                - gamma * grad_dot_dx
            ) / denominator
            old = lambda_accum[c]
            new = wp.max(old + dl, 0.0)
            dl = new - old
            wp.atomic_add(position_delta, i, wi * normal * dl)
            wp.atomic_add(position_delta, j, -wj * normal * dl)
            wp.atomic_add(position_delta_count, i, 1)
            wp.atomic_add(position_delta_count, j, 1)
            lambda_accum[c] = new


@wp.kernel
def _apply_pair_deltas(
    x: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=wp.float32),
    delta: wp.array(dtype=wp.vec3),
    count: wp.array(dtype=wp.int32),
):
    i = wp.tid()
    if inv_mass[i] > 0.0 and count[i] > 0:
        x[i] += delta[i] / float(count[i])


@wp.kernel
def _max_pair_violation(
    x: wp.array(dtype=wp.vec3),
    particle_i: wp.array(dtype=wp.int32),
    particle_j: wp.array(dtype=wp.int32),
    rest_distance: wp.array(dtype=wp.float32),
    result: wp.array(dtype=wp.float32),
):
    c = wp.tid()
    distance = wp.length(x[particle_i[c]] - x[particle_j[c]])
    wp.atomic_max(result, 0, rest_distance[c] - distance)


class ParticlePairContactConstraints:
    def __init__(self, max_contacts: int, state: SimulationState):
        self.max_contacts = int(max_contacts)
        self.state = state
        d = state.device
        self.contact_count = wp.zeros(1, dtype=wp.int32, device=d)
        self.particle_i = wp.zeros(max_contacts, dtype=wp.int32, device=d)
        self.particle_j = wp.zeros(max_contacts, dtype=wp.int32, device=d)
        self.rest_distance = wp.zeros(max_contacts, dtype=wp.float32, device=d)
        self.compliance = wp.zeros(max_contacts, dtype=wp.float32, device=d)
        self.damping_beta = wp.zeros(max_contacts, dtype=wp.float32, device=d)
        self.lambda_accum = wp.zeros(max_contacts, dtype=wp.float32, device=d)
        self.position_delta = wp.zeros(state.max_particles, dtype=wp.vec3, device=d)
        self.position_delta_count = wp.zeros(state.max_particles, dtype=wp.int32, device=d)
        self.overflow_count = wp.zeros(1, dtype=wp.int32, device=d)
        self._violation = wp.zeros(1, dtype=wp.float32, device=d)

    def clear(self) -> None:
        self.contact_count.zero_()
        self.overflow_count.zero_()
        self.lambda_accum.zero_()

    def solve(self, dt: float) -> None:
        count = self.count()
        wp.launch(
            _clear_pair_deltas,
            dim=self.state.particle_count,
            inputs=[self.position_delta, self.position_delta_count],
            device=self.state.device,
        )
        if count:
            wp.launch(
                _accumulate_pair_contacts,
                dim=count,
                inputs=[
                    self.state.x, self.state.x_prev, self.state.inv_mass,
                    self.particle_i, self.particle_j, self.rest_distance,
                    self.compliance, self.damping_beta, self.lambda_accum,
                    self.position_delta, self.position_delta_count, dt,
                ],
                device=self.state.device,
            )
            wp.launch(
                _apply_pair_deltas,
                dim=self.state.particle_count,
                inputs=[
                    self.state.x, self.state.inv_mass,
                    self.position_delta, self.position_delta_count,
                ],
                device=self.state.device,
            )

    def max_violation(self) -> float:
        self._violation.zero_()
        count = self.count()
        if count:
            wp.launch(
                _max_pair_violation,
                dim=count,
                inputs=[
                    self.state.x, self.particle_i, self.particle_j,
                    self.rest_distance, self._violation,
                ],
                device=self.state.device,
            )
        return float(self._violation.numpy()[0])

    def count(self) -> int:
        return min(int(self.contact_count.numpy()[0]), self.max_contacts)

    def overflows(self) -> int:
        return int(self.overflow_count.numpy()[0])
