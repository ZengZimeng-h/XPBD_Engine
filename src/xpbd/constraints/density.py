"""XPBD/PBF density constraints for particle fluids."""

import taichi as ti

from xpbd.collision.spatial_hash import SpatialHash3D
from xpbd.core.state import SimulationState


@ti.data_oriented
class FluidDensityConstraints:
    """One unilateral density constraint per particle.

    Unified Particle Physics treats fluid density as a constraint of the form
    rho_i / rho_0 - 1 <= 0. XPBD supplies the compliant delta-lambda update.
    For CUDA parallelism this class follows UPP's particle/constraint
    batching: compute per-fluid-constraint delta lambdas first, scatter the
    resulting mass-weighted position deltas to all affected fluid and solid
    particles, then apply UPP constraint averaging/SOR. This is a documented
    parallel adaptation of the paper update, not a separate MPM-style solver.
    """

    def __init__(self, state: SimulationState, grid: SpatialHash3D):
        self.state = state
        self.grid = grid
        self.density = ti.field(dtype=ti.f32, shape=self.state.max_particles)
        self.constraint_value = ti.field(dtype=ti.f32, shape=self.state.max_particles)
        self.lambda_accum = ti.field(dtype=ti.f32, shape=self.state.max_particles)
        self.delta_lambda = ti.field(dtype=ti.f32, shape=self.state.max_particles)
        self.position_delta = ti.Vector.field(3, dtype=ti.f32, shape=self.state.max_particles)
        self.position_delta_count = ti.field(dtype=ti.i32, shape=self.state.max_particles)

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
    def compute_densities(
        self,
        particle_mass: ti.f32,
        h: ti.f32,
        fluid_phase: ti.i32,
        solid_phase: ti.i32,
        solid_particle_mass: ti.f32,
        solid_density_scale: ti.f32,
    ):
        n = self.state.particle_count[None]
        for i in range(self.state.max_particles):
            if i < n and self.state.phase[i] == fluid_phase:
                rho = particle_mass * self._poly6(0.0, h)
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
                                    if j >= 0 and j != i:
                                        if self.state.phase[j] == fluid_phase:
                                            r = self.state.x[i] - self.state.x[j]
                                            rho += particle_mass * self._poly6(r.dot(r), h)
                                        elif self.state.phase[j] == solid_phase:
                                            support_scale = (
                                                solid_density_scale
                                                * self.state.density_support_scale[j]
                                            )
                                            if support_scale > 0.0:
                                                r = self.state.x[i] - self.state.x[j]
                                                rho += (
                                                    support_scale
                                                    * solid_particle_mass
                                                    * self._poly6(r.dot(r), h)
                                                )
                self.density[i] = rho
            else:
                self.density[i] = 0.0
                self.constraint_value[i] = 0.0
                self.delta_lambda[i] = 0.0

    @ti.kernel
    def compute_lambdas(
        self,
        dt: ti.f32,
        rest_density: ti.f32,
        particle_mass: ti.f32,
        h: ti.f32,
        compliance: ti.f32,
        damping_beta: ti.f32,
        fluid_phase: ti.i32,
        solid_phase: ti.i32,
        solid_particle_mass: ti.f32,
        solid_density_scale: ti.f32,
    ):
        n = self.state.particle_count[None]
        alpha = compliance / (dt * dt)
        beta_tilde = dt * dt * damping_beta
        gamma = alpha * beta_tilde / dt

        for i in range(self.state.max_particles):
            if i < n and self.state.phase[i] == fluid_phase:
                rho = particle_mass * self._poly6(0.0, h)
                grad_i = ti.Vector([0.0, 0.0, 0.0])
                grad_sum = 0.0
                grad_dot_dx = 0.0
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
                                    if j >= 0 and j != i:
                                        if self.state.phase[j] == fluid_phase:
                                            r = self.state.x[i] - self.state.x[j]
                                            rho += particle_mass * self._poly6(r.dot(r), h)

                                            grad_j = particle_mass * self._spiky_grad(r, h) / rest_density
                                            grad_i += grad_j
                                            grad_sum += self.state.inv_mass[j] * grad_j.dot(grad_j)
                                            grad_dot_dx += (-grad_j).dot(
                                                self.state.x[j] - self.state.x_prev[j]
                                            )
                                        elif self.state.phase[j] == solid_phase:
                                            support_scale = (
                                                solid_density_scale
                                                * self.state.density_support_scale[j]
                                            )
                                            if support_scale > 0.0:
                                                r = self.state.x[i] - self.state.x[j]
                                                rho += (
                                                    support_scale
                                                    * solid_particle_mass
                                                    * self._poly6(r.dot(r), h)
                                                )
                                                grad_solid = (
                                                    support_scale
                                                    * solid_particle_mass
                                                    * self._spiky_grad(r, h)
                                                    / rest_density
                                                )
                                                grad_i += grad_solid
                                                grad_sum += self.state.inv_mass[j] * grad_solid.dot(grad_solid)
                                                grad_dot_dx += (-grad_solid).dot(
                                                    self.state.x[j] - self.state.x_prev[j]
                                                )

                grad_sum += self.state.inv_mass[i] * grad_i.dot(grad_i)
                grad_dot_dx += grad_i.dot(self.state.x[i] - self.state.x_prev[i])
                c = rho / rest_density - 1.0
                if c < 0.0:
                    c = 0.0

                self.density[i] = rho
                self.constraint_value[i] = c
                self.delta_lambda[i] = 0.0

                if c > 0.0:
                    # XPBD Sec. 5, Eq. 26: optional Rayleigh-style
                    # constraint damping. This is not a global velocity
                    # attenuation; the damping term acts along grad C and is
                    # folded into the same compliant density update.
                    damping_term = gamma * grad_dot_dx
                    denominator = (1.0 + gamma) * grad_sum + alpha
                    if denominator > 0.0:
                        dl = (
                            -c - alpha * self.lambda_accum[i] - damping_term
                        ) / denominator
                        self.delta_lambda[i] = dl
                        self.lambda_accum[i] += dl
                else:
                    self.lambda_accum[i] = 0.0
            else:
                self.density[i] = 0.0
                self.constraint_value[i] = 0.0
                self.delta_lambda[i] = 0.0
                self.lambda_accum[i] = 0.0

    @ti.kernel
    def compute_position_deltas(
        self,
        rest_density: ti.f32,
        particle_mass: ti.f32,
        h: ti.f32,
        fluid_phase: ti.i32,
        solid_phase: ti.i32,
        solid_particle_mass: ti.f32,
        solid_density_scale: ti.f32,
        artificial_pressure_k: ti.f32,
        artificial_pressure_delta_q: ti.f32,
    ):
        n = self.state.particle_count[None]
        delta_q = artificial_pressure_delta_q * h
        w_delta_q = self._poly6(delta_q * delta_q, h)
        for i in range(self.state.max_particles):
            self.position_delta[i] = ti.Vector([0.0, 0.0, 0.0])
            self.position_delta_count[i] = 0

        for i in range(self.state.max_particles):
            if i < n and self.state.phase[i] == fluid_phase:
                correction_i = ti.Vector([0.0, 0.0, 0.0])
                correction_i_count = 0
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
                                    if j >= 0 and j != i:
                                        if self.state.phase[j] == fluid_phase:
                                            r = self.state.x[i] - self.state.x[j]
                                            grad = particle_mass * self._spiky_grad(r, h) / rest_density
                                            pair_delta_lambda = self.delta_lambda[i]
                                            if artificial_pressure_k > 0.0 and w_delta_q > 0.0:
                                                # PBF artificial pressure, Eq. 13:
                                                # s_corr = -k * (W(r, h) / W(delta_q, h))^4.
                                                # This parallel scatter processes constraint i
                                                # and j separately, so each direction receives
                                                # half of s_corr; together the pair matches the
                                                # paper's lambda_i + lambda_j + s_corr term.
                                                ratio = self._poly6(r.dot(r), h) / w_delta_q
                                                ratio2 = ratio * ratio
                                                s_corr = -artificial_pressure_k * ratio2 * ratio2
                                                pair_delta_lambda += 0.5 * s_corr

                                            if pair_delta_lambda != 0.0:
                                                correction_j = -self.state.inv_mass[j] * grad * pair_delta_lambda
                                                correction_i += self.state.inv_mass[i] * grad * pair_delta_lambda
                                                correction_i_count = 1
                                                ti.atomic_add(self.position_delta[j][0], correction_j[0])
                                                ti.atomic_add(self.position_delta[j][1], correction_j[1])
                                                ti.atomic_add(self.position_delta[j][2], correction_j[2])
                                                ti.atomic_add(self.position_delta_count[j], 1)
                                        elif self.state.phase[j] == solid_phase:
                                            support_scale = (
                                                solid_density_scale
                                                * self.state.density_support_scale[j]
                                            )
                                            if support_scale > 0.0:
                                                r = self.state.x[i] - self.state.x[j]
                                                grad = (
                                                    support_scale
                                                    * solid_particle_mass
                                                    * self._spiky_grad(r, h)
                                                    / rest_density
                                                )
                                                if self.delta_lambda[i] != 0.0:
                                                    correction_j = -self.state.inv_mass[j] * grad * self.delta_lambda[i]
                                                    correction_i += self.state.inv_mass[i] * grad * self.delta_lambda[i]
                                                    correction_i_count = 1
                                                    ti.atomic_add(self.position_delta[j][0], correction_j[0])
                                                    ti.atomic_add(self.position_delta[j][1], correction_j[1])
                                                    ti.atomic_add(self.position_delta[j][2], correction_j[2])
                                                    ti.atomic_add(self.position_delta_count[j], 1)

                if correction_i_count > 0:
                    ti.atomic_add(self.position_delta[i][0], correction_i[0])
                    ti.atomic_add(self.position_delta[i][1], correction_i[1])
                    ti.atomic_add(self.position_delta[i][2], correction_i[2])
                    ti.atomic_add(self.position_delta_count[i], 1)

    @ti.kernel
    def apply_position_deltas(self, density_relaxation: ti.f32):
        n = self.state.particle_count[None]
        for i in range(self.state.max_particles):
            count = self.position_delta_count[i]
            if i < n and self.state.inv_mass[i] > 0.0 and count > 0:
                # Genesis' PBD liquid solver accumulates density dpos and
                # scales it by density_relaxation; it does not divide the
                # pressure correction by the number of constraints affecting
                # the particle. Keeping the sum is important in dense piles:
                # averaging makes bottom particles receive weaker pressure
                # exactly when more density constraints are active.
                scale = density_relaxation
                self.state.x[i] += self.position_delta[i] * scale
