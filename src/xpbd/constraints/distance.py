"""XPBD distance constraints."""

import taichi as ti

from xpbd.core.state import SimulationState


@ti.data_oriented
class DistanceConstraints:
    """Preallocated XPBD distance constraints."""

    def __init__(self, max_constraints: int, state: SimulationState):
        self.max_constraints = int(max_constraints)
        self.state = state
        # Graph colors preserve XPBD's Gauss-Seidel update while avoiding
        # parallel CUDA writes to the same particle inside one color batch.
        self.color_count = 2
        self.constraint_count = ti.field(dtype=ti.i32, shape=())
        self.particle_i = ti.field(dtype=ti.i32, shape=self.max_constraints)
        self.particle_j = ti.field(dtype=ti.i32, shape=self.max_constraints)
        self.color = ti.field(dtype=ti.i32, shape=self.max_constraints)
        self.rest_length = ti.field(dtype=ti.f32, shape=self.max_constraints)
        self.compliance = ti.field(dtype=ti.f32, shape=self.max_constraints)
        self.lambda_accum = ti.field(dtype=ti.f32, shape=self.max_constraints)

    @ti.kernel
    def clear(self):
        self.constraint_count[None] = 0
        for c in range(self.max_constraints):
            self.particle_i[c] = 0
            self.particle_j[c] = 0
            self.color[c] = 0
            self.rest_length[c] = 0.0
            self.compliance[c] = 0.0
            self.lambda_accum[c] = 0.0

    @ti.kernel
    def initialize_chain(self, particle_count: ti.i32, spacing: ti.f32, compliance: ti.f32):
        count = particle_count - 1
        if count < 0:
            count = 0
        if count > self.max_constraints:
            count = self.max_constraints

        self.constraint_count[None] = count
        for c in range(self.max_constraints):
            if c < count:
                self.particle_i[c] = c
                self.particle_j[c] = c + 1
                self.color[c] = c % 2
                self.rest_length[c] = spacing
                self.compliance[c] = compliance
                self.lambda_accum[c] = 0.0
            else:
                self.particle_i[c] = 0
                self.particle_j[c] = 0
                self.color[c] = 0
                self.rest_length[c] = 0.0
                self.compliance[c] = 0.0
                self.lambda_accum[c] = 0.0

    @ti.kernel
    def reset_lambdas(self):
        count = self.constraint_count[None]
        for c in range(self.max_constraints):
            if c < count:
                self.lambda_accum[c] = 0.0

    def solve(self, dt: float):
        for color_index in range(self.color_count):
            self._solve_color(dt, color_index)

    @ti.kernel
    def _solve_color(self, dt: ti.f32, color_index: ti.i32):
        count = self.constraint_count[None]
        eps = 1.0e-8

        for c in range(self.max_constraints):
            if c < count and self.color[c] == color_index:
                i = self.particle_i[c]
                j = self.particle_j[c]
                xi = self.state.x[i]
                xj = self.state.x[j]
                wi = self.state.inv_mass[i]
                wj = self.state.inv_mass[j]

                delta = xi - xj
                squared_length = delta.dot(delta)

                if squared_length > eps:
                    length = ti.sqrt(squared_length)
                    grad_i = delta / length
                    constraint_value = length - self.rest_length[c]
                    alpha = self.compliance[c] / (dt * dt)
                    denominator = wi + wj + alpha

                    if denominator > 0.0:
                        delta_lambda = (
                            -constraint_value - alpha * self.lambda_accum[c]
                        ) / denominator
                        correction = grad_i * delta_lambda
                        self.state.x[i] += wi * correction
                        self.state.x[j] -= wj * correction
                        self.lambda_accum[c] += delta_lambda

    def count(self) -> int:
        return int(self.constraint_count[None])
