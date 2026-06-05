"""XPBD/PBF density constraints for particle fluids."""

import taichi as ti

from xpbd.collision.spatial_hash import SpatialHash3D
from xpbd.core.state import SimulationState


@ti.data_oriented
class FluidDensityConstraints:
    """One unilateral density constraint per particle.

    Unified Particle Physics treats fluid density as a constraint of the form
    rho_i / rho_0 - 1 <= 0. XPBD supplies the compliant delta-lambda update.
    For CUDA parallelism this class follows the common PBF/Jacobi split:
    compute per-particle delta lambdas first, then apply position deltas from
    the current iteration's lambdas. This is a documented parallel adaptation
    of the paper constraint update, not a separate MPM-style solver.
    """

    def __init__(self, state: SimulationState, grid: SpatialHash3D):
        self.state = state
        self.grid = grid
        self.density = ti.field(dtype=ti.f32, shape=self.state.max_particles)
        self.constraint_value = ti.field(dtype=ti.f32, shape=self.state.max_particles)
        self.lambda_accum = ti.field(dtype=ti.f32, shape=self.state.max_particles)
        self.delta_lambda = ti.field(dtype=ti.f32, shape=self.state.max_particles)
        self.position_delta = ti.Vector.field(3, dtype=ti.f32, shape=self.state.max_particles)

    @ti.func
    def _poly6(self, r2: ti.f32, h: ti.f32) -> ti.f32:
        result = 0.0
        h2 = h * h
        if r2 < h2:
            x = h2 - r2
            h3 = h * h * h
            h9 = h3 * h3 * h3
            result = 1.566681471060845 * x * x * x / h9
        return result

    @ti.func
    def _spiky_grad(self, r: ti.template(), h: ti.f32):
        result = ti.Vector([0.0, 0.0, 0.0])
        r2 = r.dot(r)
        if r2 > 1.0e-12:
            length = ti.sqrt(r2)
            if length < h:
                h3 = h * h * h
                h6 = h3 * h3
                scale = -14.32394487827058 * (h - length) * (h - length) / h6
                result = scale * r / length
        return result

    @ti.kernel
    def reset_lambdas(self):
        n = self.state.particle_count[None]
        for i in range(self.state.max_particles):
            if i < n:
                self.lambda_accum[i] = 0.0
                self.delta_lambda[i] = 0.0

    @ti.kernel
    def compute_densities(self, particle_mass: ti.f32, h: ti.f32):
        n = self.state.particle_count[None]
        for i in range(self.state.max_particles):
            if i < n:
                rho = particle_mass * self._poly6(0.0, h)
                neighbor_count = self.grid.neighbor_counts[i]
                for slot in range(self.grid.max_neighbors_per_particle):
                    if slot < neighbor_count:
                        j = self.grid.neighbors[i, slot]
                        r = self.state.x[i] - self.state.x[j]
                        rho += particle_mass * self._poly6(r.dot(r), h)
                self.density[i] = rho
            else:
                self.density[i] = 0.0

    @ti.kernel
    def compute_lambdas(
        self,
        dt: ti.f32,
        rest_density: ti.f32,
        particle_mass: ti.f32,
        h: ti.f32,
        compliance: ti.f32,
    ):
        n = self.state.particle_count[None]
        alpha = compliance / (dt * dt)

        for i in range(self.state.max_particles):
            if i < n:
                rho = particle_mass * self._poly6(0.0, h)
                grad_i = ti.Vector([0.0, 0.0, 0.0])
                grad_sum = 0.0
                neighbor_count = self.grid.neighbor_counts[i]

                for slot in range(self.grid.max_neighbors_per_particle):
                    if slot < neighbor_count:
                        j = self.grid.neighbors[i, slot]
                        r = self.state.x[i] - self.state.x[j]
                        rho += particle_mass * self._poly6(r.dot(r), h)

                        grad_j = particle_mass * self._spiky_grad(r, h) / rest_density
                        grad_i += grad_j
                        grad_sum += self.state.inv_mass[j] * grad_j.dot(grad_j)

                grad_sum += self.state.inv_mass[i] * grad_i.dot(grad_i)
                c = rho / rest_density - 1.0
                if c < 0.0:
                    c = 0.0

                self.density[i] = rho
                self.constraint_value[i] = c
                self.delta_lambda[i] = 0.0

                if c > 0.0:
                    denominator = grad_sum + alpha
                    if denominator > 0.0:
                        dl = (-c - alpha * self.lambda_accum[i]) / denominator
                        self.delta_lambda[i] = dl
                        self.lambda_accum[i] += dl
                else:
                    self.lambda_accum[i] = 0.0
            else:
                self.density[i] = 0.0
                self.constraint_value[i] = 0.0
                self.delta_lambda[i] = 0.0

    @ti.kernel
    def compute_position_deltas(self, rest_density: ti.f32, particle_mass: ti.f32, h: ti.f32):
        n = self.state.particle_count[None]
        for i in range(self.state.max_particles):
            if i < n:
                delta = ti.Vector([0.0, 0.0, 0.0])
                neighbor_count = self.grid.neighbor_counts[i]

                for slot in range(self.grid.max_neighbors_per_particle):
                    if slot < neighbor_count:
                        j = self.grid.neighbors[i, slot]
                        r = self.state.x[i] - self.state.x[j]
                        grad = particle_mass * self._spiky_grad(r, h) / rest_density
                        delta += (self.delta_lambda[i] + self.delta_lambda[j]) * grad

                self.position_delta[i] = self.state.inv_mass[i] * delta
            else:
                self.position_delta[i] = ti.Vector([0.0, 0.0, 0.0])

    @ti.kernel
    def apply_position_deltas(self):
        n = self.state.particle_count[None]
        for i in range(self.state.max_particles):
            if i < n and self.state.inv_mass[i] > 0.0:
                self.state.x[i] += self.position_delta[i]

