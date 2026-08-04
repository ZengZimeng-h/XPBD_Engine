"""XPBD unilateral contact constraints."""

import taichi as ti

from xpbd.core.state import SimulationState


@ti.data_oriented
class ContactConstraints:
    """Fixed-capacity particle-to-static-halfspace contact buffer.

    Each contact stores a constraint C(x) = n dot x - offset >= 0. The XPBD
    solve uses the paper's compliant update and clamps accumulated lambda to
    be non-negative, which keeps the unilateral contact from pulling particles
    toward the boundary after penetration is resolved.
    """

    def __init__(self, max_contacts: int, state: SimulationState):
        self.max_contacts = int(max_contacts)
        self.state = state
        self.contact_count = ti.field(dtype=ti.i32, shape=())
        self.particle = ti.field(dtype=ti.i32, shape=self.max_contacts)
        self.normal = ti.Vector.field(3, dtype=ti.f32, shape=self.max_contacts)
        self.offset = ti.field(dtype=ti.f32, shape=self.max_contacts)
        self.compliance = ti.field(dtype=ti.f32, shape=self.max_contacts)
        self.damping_beta = ti.field(dtype=ti.f32, shape=self.max_contacts)
        self.lambda_accum = ti.field(dtype=ti.f32, shape=self.max_contacts)
        self.overflow_count = ti.field(dtype=ti.i32, shape=())
        self.position_delta = ti.Vector.field(
            3, dtype=ti.f32, shape=self.state.max_particles
        )
        self.position_delta_count = ti.field(
            dtype=ti.i32, shape=self.state.max_particles
        )

    @ti.kernel
    def clear(self):
        self.contact_count[None] = 0
        self.overflow_count[None] = 0
        zero = ti.Vector([0.0, 0.0, 0.0])
        for c in range(self.max_contacts):
            self.particle[c] = 0
            self.normal[c] = zero
            self.offset[c] = 0.0
            self.compliance[c] = 0.0
            self.damping_beta[c] = 0.0
            self.lambda_accum[c] = 0.0
        for i in range(self.state.max_particles):
            self.position_delta[i] = zero
            self.position_delta_count[i] = 0

    def solve(self, dt: float):
        self._clear_position_deltas()
        self._accumulate_position_deltas(dt)
        self._apply_position_deltas()

    @ti.kernel
    def _clear_position_deltas(self):
        zero = ti.Vector([0.0, 0.0, 0.0])
        for i in range(self.state.max_particles):
            self.position_delta[i] = zero
            self.position_delta_count[i] = 0

    @ti.kernel
    def _accumulate_position_deltas(self, dt: ti.f32):
        count = self.contact_count[None]
        for c in range(self.max_contacts):
            if c < count:
                i = self.particle[c]
                w = self.state.inv_mass[i]
                alpha = self.compliance[c] / (dt * dt)
                beta_tilde = dt * dt * self.damping_beta[c]
                gamma = alpha * beta_tilde / dt
                constraint_value = self.normal[c].dot(self.state.x[i]) - self.offset[c]
                grad_dot_dx = self.normal[c].dot(self.state.x[i] - self.state.x_prev[i])
                denominator = (1.0 + gamma) * w + alpha

                if denominator > 0.0:
                    # XPBD Sec. 5 damping acts along the contact normal. The
                    # accumulated multiplier is still clamped for unilateral
                    # non-penetration.
                    delta_lambda = (
                        -constraint_value
                        - alpha * self.lambda_accum[c]
                        - gamma * grad_dot_dx
                    ) / denominator
                    lambda_old = self.lambda_accum[c]
                    lambda_new = ti.max(lambda_old + delta_lambda, 0.0)
                    delta_lambda = lambda_new - lambda_old
                    correction = w * self.normal[c] * delta_lambda
                    ti.atomic_add(self.position_delta[i][0], correction[0])
                    ti.atomic_add(self.position_delta[i][1], correction[1])
                    ti.atomic_add(self.position_delta[i][2], correction[2])
                    ti.atomic_add(self.position_delta_count[i], 1)
                    self.lambda_accum[c] = lambda_new

    @ti.kernel
    def _apply_position_deltas(self):
        n = self.state.particle_count[None]
        for i in range(self.state.max_particles):
            count = self.position_delta_count[i]
            if i < n and self.state.inv_mass[i] > 0.0 and count > 0:
                # UPP Sec. 3 constraint averaging, omega=1. This is the same
                # race-free Jacobi update used by the Warp backend.
                self.state.x[i] += self.position_delta[i] / ti.cast(count, ti.f32)

    @ti.kernel
    def max_violation(self) -> ti.f32:
        count = self.contact_count[None]
        result = 0.0
        for c in range(self.max_contacts):
            if c < count:
                i = self.particle[c]
                constraint_value = self.normal[c].dot(self.state.x[i]) - self.offset[c]
                result = ti.max(result, -constraint_value)
        return result

    def count(self) -> int:
        return int(self.contact_count[None])

    def overflows(self) -> int:
        return int(self.overflow_count[None])
