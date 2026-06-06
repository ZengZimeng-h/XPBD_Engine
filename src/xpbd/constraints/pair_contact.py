"""XPBD unilateral particle-pair contact constraints."""

import taichi as ti

from xpbd.core.state import SimulationState


@ti.data_oriented
class ParticlePairContactConstraints:
    """Fixed-capacity contact buffer for dynamic particle pairs.

    Each contact stores C(x) = ||x_i - x_j|| - rest_distance >= 0. The solver
    uses XPBD's compliant delta-lambda update with a non-negative accumulated
    multiplier. Contacts are regenerated from the spatial hash, so this class
    uses a Jacobi-style CUDA adaptation from UPP: each contact computes its
    correction, atomically accumulates per-particle deltas and contribution
    counts, then applies the averaged delta. This avoids parallel write
    conflicts while remaining a controlled approximation of the paper's
    Gauss-Seidel projection order.
    """

    def __init__(self, max_contacts: int, state: SimulationState):
        self.max_contacts = int(max_contacts)
        self.state = state
        self.contact_count = ti.field(dtype=ti.i32, shape=())
        self.particle_i = ti.field(dtype=ti.i32, shape=self.max_contacts)
        self.particle_j = ti.field(dtype=ti.i32, shape=self.max_contacts)
        self.rest_distance = ti.field(dtype=ti.f32, shape=self.max_contacts)
        self.compliance = ti.field(dtype=ti.f32, shape=self.max_contacts)
        self.damping_beta = ti.field(dtype=ti.f32, shape=self.max_contacts)
        self.lambda_accum = ti.field(dtype=ti.f32, shape=self.max_contacts)
        self.position_delta = ti.Vector.field(3, dtype=ti.f32, shape=self.state.max_particles)
        self.position_delta_count = ti.field(dtype=ti.i32, shape=self.state.max_particles)
        self.overflow_count = ti.field(dtype=ti.i32, shape=())

    @ti.kernel
    def clear(self):
        self.contact_count[None] = 0
        self.overflow_count[None] = 0
        zero = ti.Vector([0.0, 0.0, 0.0])

        for c in range(self.max_contacts):
            self.particle_i[c] = 0
            self.particle_j[c] = 0
            self.rest_distance[c] = 0.0
            self.compliance[c] = 0.0
            self.damping_beta[c] = 0.0
            self.lambda_accum[c] = 0.0

        for i in range(self.state.max_particles):
            self.position_delta[i] = zero
            self.position_delta_count[i] = 0

    @ti.kernel
    def reset_position_deltas(self):
        zero = ti.Vector([0.0, 0.0, 0.0])
        for i in range(self.state.max_particles):
            self.position_delta[i] = zero
            self.position_delta_count[i] = 0

    def solve(self, dt: float) -> None:
        self.reset_position_deltas()
        self._accumulate_position_deltas(dt)
        self._apply_position_deltas()

    @ti.kernel
    def _accumulate_position_deltas(self, dt: ti.f32):
        count = self.contact_count[None]
        eps = 1.0e-8

        for c in range(self.max_contacts):
            if c < count:
                i = self.particle_i[c]
                j = self.particle_j[c]
                wi = self.state.inv_mass[i]
                wj = self.state.inv_mass[j]
                delta = self.state.x[i] - self.state.x[j]
                squared_length = delta.dot(delta)

                if squared_length > eps:
                    distance = ti.sqrt(squared_length)
                    normal = delta / distance
                    constraint_value = distance - self.rest_distance[c]
                    alpha = self.compliance[c] / (dt * dt)
                    beta_tilde = dt * dt * self.damping_beta[c]
                    gamma = alpha * beta_tilde / dt
                    grad_dot_dx = normal.dot(
                        (self.state.x[i] - self.state.x_prev[i])
                        - (self.state.x[j] - self.state.x_prev[j])
                    )
                    grad_sum = wi + wj
                    denominator = (1.0 + gamma) * grad_sum + alpha

                    if denominator > 0.0:
                        # XPBD Sec. 5 damping is folded into the same
                        # unilateral delta-lambda update, then clamped so
                        # contact never pulls particles together.
                        delta_lambda = (
                            -constraint_value
                            - alpha * self.lambda_accum[c]
                            - gamma * grad_dot_dx
                        ) / denominator
                        lambda_old = self.lambda_accum[c]
                        lambda_new = ti.max(lambda_old + delta_lambda, 0.0)
                        delta_lambda = lambda_new - lambda_old

                        correction_i = wi * normal * delta_lambda
                        correction_j = -wj * normal * delta_lambda
                        ti.atomic_add(self.position_delta[i][0], correction_i[0])
                        ti.atomic_add(self.position_delta[i][1], correction_i[1])
                        ti.atomic_add(self.position_delta[i][2], correction_i[2])
                        ti.atomic_add(self.position_delta[j][0], correction_j[0])
                        ti.atomic_add(self.position_delta[j][1], correction_j[1])
                        ti.atomic_add(self.position_delta[j][2], correction_j[2])
                        ti.atomic_add(self.position_delta_count[i], 1)
                        ti.atomic_add(self.position_delta_count[j], 1)
                        self.lambda_accum[c] = lambda_new

    @ti.kernel
    def _apply_position_deltas(self):
        n = self.state.particle_count[None]
        for i in range(self.state.max_particles):
            count = self.position_delta_count[i]
            if i < n and self.state.inv_mass[i] > 0.0 and count > 0:
                # UPP Sec. 4 constraint averaging uses omega / n_i. Pair
                # contacts currently use omega=1.0 to avoid a new scene-level
                # relaxation parameter while preserving the averaging step.
                self.state.x[i] += self.position_delta[i] / ti.cast(count, ti.f32)

    @ti.kernel
    def max_violation(self) -> ti.f32:
        count = self.contact_count[None]
        result = 0.0
        for c in range(self.max_contacts):
            if c < count:
                i = self.particle_i[c]
                j = self.particle_j[c]
                delta = self.state.x[i] - self.state.x[j]
                distance = ti.sqrt(delta.dot(delta))
                result = ti.max(result, self.rest_distance[c] - distance)
        return result

    def count(self) -> int:
        return int(self.contact_count[None])

    def overflows(self) -> int:
        return int(self.overflow_count[None])
