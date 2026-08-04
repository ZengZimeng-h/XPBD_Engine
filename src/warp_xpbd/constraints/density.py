"""Unified-particle XPBD fluid density constraints using Warp HashGrid."""

from __future__ import annotations

import warp as wp

from warp_xpbd.collision.spatial_hash import SpatialHash3D
from warp_xpbd.core.state import SimulationState


@wp.func
def _poly6(r2: float, h: float) -> float:
    result = float(0.0)
    h2 = h * h
    if r2 < h2:
        q = h2 - r2
        h3 = h * h * h
        result = 1.566681471060845 * q * q * q / (h3 * h3 * h3)
    return result


@wp.func
def _spiky_grad(r: wp.vec3, h: float) -> wp.vec3:
    result = wp.vec3(0.0)
    r2 = wp.dot(r, r)
    if r2 > 1.0e-12:
        length = wp.sqrt(r2)
        if length < h:
            h3 = h * h * h
            scale = -14.32394487827058 * (h - length) * (h - length) / (h3 * h3)
            result = scale * r / length
    return result


@wp.kernel
def _reset_density_lambdas(
    lambda_accum: wp.array(dtype=wp.float32),
    delta_lambda: wp.array(dtype=wp.float32),
):
    i = wp.tid()
    lambda_accum[i] = 0.0
    delta_lambda[i] = 0.0


@wp.kernel
def _compute_densities(
    grid: wp.uint64,
    x: wp.array(dtype=wp.vec3),
    phase: wp.array(dtype=wp.int32),
    support: wp.array(dtype=wp.float32),
    density: wp.array(dtype=wp.float32),
    constraint_value: wp.array(dtype=wp.float32),
    particle_mass: wp.float32,
    h: wp.float32,
    rest_density: wp.float32,
    fluid_phase: wp.int32,
    solid_phase: wp.int32,
    solid_particle_mass: wp.float32,
    solid_density_scale: wp.float32,
):
    i = wp.tid()
    if phase[i] == fluid_phase:
        rho = particle_mass * _poly6(0.0, h)
        query = wp.hash_grid_query(grid, x[i], h)
        for j in query:
            if j != i:
                r = x[i] - x[j]
                if phase[j] == fluid_phase:
                    rho += particle_mass * _poly6(wp.dot(r, r), h)
                elif phase[j] == solid_phase:
                    scale = solid_density_scale * support[j]
                    if scale > 0.0:
                        rho += scale * solid_particle_mass * _poly6(wp.dot(r, r), h)
        density[i] = rho
        constraint_value[i] = rho / rest_density - 1.0
    else:
        density[i] = 0.0
        constraint_value[i] = 0.0


@wp.kernel
def _compute_density_lambdas(
    grid: wp.uint64,
    x: wp.array(dtype=wp.vec3),
    x_prev: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=wp.float32),
    phase: wp.array(dtype=wp.int32),
    support: wp.array(dtype=wp.float32),
    density: wp.array(dtype=wp.float32),
    constraint_value: wp.array(dtype=wp.float32),
    lambda_accum: wp.array(dtype=wp.float32),
    delta_lambda: wp.array(dtype=wp.float32),
    dt: wp.float32,
    rest_density: wp.float32,
    particle_mass: wp.float32,
    h: wp.float32,
    compliance: wp.float32,
    damping_beta: wp.float32,
    fluid_phase: wp.int32,
    solid_phase: wp.int32,
    solid_particle_mass: wp.float32,
    solid_density_scale: wp.float32,
):
    i = wp.tid()
    if phase[i] == fluid_phase:
        rho = particle_mass * _poly6(0.0, h)
        grad_i = wp.vec3(0.0)
        grad_sum = float(0.0)
        grad_dot_dx = float(0.0)
        query = wp.hash_grid_query(grid, x[i], h)
        for j in query:
            if j != i:
                r = x[i] - x[j]
                grad_j = wp.vec3(0.0)
                if phase[j] == fluid_phase:
                    rho += particle_mass * _poly6(wp.dot(r, r), h)
                    grad_j = particle_mass * _spiky_grad(r, h) / rest_density
                elif phase[j] == solid_phase:
                    scale = solid_density_scale * support[j]
                    if scale > 0.0:
                        rho += scale * solid_particle_mass * _poly6(wp.dot(r, r), h)
                        grad_j = scale * solid_particle_mass * _spiky_grad(r, h) / rest_density
                grad_i += grad_j
                grad_sum += inv_mass[j] * wp.dot(grad_j, grad_j)
                grad_dot_dx += wp.dot(-grad_j, x[j] - x_prev[j])

        grad_sum += inv_mass[i] * wp.dot(grad_i, grad_i)
        grad_dot_dx += wp.dot(grad_i, x[i] - x_prev[i])
        c = wp.max(rho / rest_density - 1.0, 0.0)
        density[i] = rho
        constraint_value[i] = c
        delta_lambda[i] = 0.0
        if c > 0.0:
            alpha_tilde = compliance / (dt * dt)
            gamma = alpha_tilde * (dt * dt * damping_beta) / dt
            denominator = (1.0 + gamma) * grad_sum + alpha_tilde
            if denominator > 0.0:
                dl = (
                    -c - alpha_tilde * lambda_accum[i] - gamma * grad_dot_dx
                ) / denominator
                delta_lambda[i] = dl
                lambda_accum[i] += dl
        else:
            lambda_accum[i] = 0.0
    else:
        density[i] = 0.0
        constraint_value[i] = 0.0
        delta_lambda[i] = 0.0
        lambda_accum[i] = 0.0


@wp.kernel
def _clear_position_deltas(
    position_delta: wp.array(dtype=wp.vec3),
    position_delta_count: wp.array(dtype=wp.int32),
):
    i = wp.tid()
    position_delta[i] = wp.vec3(0.0)
    position_delta_count[i] = 0


@wp.kernel
def _compute_density_position_deltas(
    grid: wp.uint64,
    x: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=wp.float32),
    phase: wp.array(dtype=wp.int32),
    support: wp.array(dtype=wp.float32),
    delta_lambda: wp.array(dtype=wp.float32),
    position_delta: wp.array(dtype=wp.vec3),
    position_delta_count: wp.array(dtype=wp.int32),
    rest_density: wp.float32,
    particle_mass: wp.float32,
    h: wp.float32,
    fluid_phase: wp.int32,
    solid_phase: wp.int32,
    solid_particle_mass: wp.float32,
    solid_density_scale: wp.float32,
    artificial_pressure_k: wp.float32,
    artificial_pressure_delta_q: wp.float32,
):
    i = wp.tid()
    if phase[i] == fluid_phase:
        correction_i = wp.vec3(0.0)
        affected = int(0)
        delta_q = artificial_pressure_delta_q * h
        w_delta_q = _poly6(delta_q * delta_q, h)
        query = wp.hash_grid_query(grid, x[i], h)
        for j in query:
            if j != i:
                r = x[i] - x[j]
                if phase[j] == fluid_phase:
                    grad = particle_mass * _spiky_grad(r, h) / rest_density
                    pair_dl = delta_lambda[i]
                    if artificial_pressure_k > 0.0 and w_delta_q > 0.0:
                        ratio = _poly6(wp.dot(r, r), h) / w_delta_q
                        ratio2 = ratio * ratio
                        pair_dl += -0.5 * artificial_pressure_k * ratio2 * ratio2
                    if pair_dl != 0.0:
                        correction_j = -inv_mass[j] * grad * pair_dl
                        correction_i += inv_mass[i] * grad * pair_dl
                        wp.atomic_add(position_delta, j, correction_j)
                        wp.atomic_add(position_delta_count, j, 1)
                        affected = 1
                elif phase[j] == solid_phase:
                    scale = solid_density_scale * support[j]
                    if scale > 0.0 and delta_lambda[i] != 0.0:
                        grad = (
                            scale
                            * solid_particle_mass
                            * _spiky_grad(r, h)
                            / rest_density
                        )
                        correction_j = -inv_mass[j] * grad * delta_lambda[i]
                        correction_i += inv_mass[i] * grad * delta_lambda[i]
                        wp.atomic_add(position_delta, j, correction_j)
                        wp.atomic_add(position_delta_count, j, 1)
                        affected = 1
        if affected:
            wp.atomic_add(position_delta, i, correction_i)
            wp.atomic_add(position_delta_count, i, 1)


@wp.kernel
def _apply_density_position_deltas(
    x: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=wp.float32),
    position_delta: wp.array(dtype=wp.vec3),
    position_delta_count: wp.array(dtype=wp.int32),
    relaxation: wp.float32,
):
    i = wp.tid()
    if inv_mass[i] > 0.0 and position_delta_count[i] > 0:
        x[i] += position_delta[i] * relaxation


class FluidDensityConstraints:
    def __init__(self, state: SimulationState, grid: SpatialHash3D):
        self.state = state
        self.grid = grid
        n = state.max_particles
        device = state.device
        self.density = wp.zeros(n, dtype=wp.float32, device=device)
        self.constraint_value = wp.zeros(n, dtype=wp.float32, device=device)
        self.lambda_accum = wp.zeros(n, dtype=wp.float32, device=device)
        self.delta_lambda = wp.zeros(n, dtype=wp.float32, device=device)
        self.position_delta = wp.zeros(n, dtype=wp.vec3, device=device)
        self.position_delta_count = wp.zeros(n, dtype=wp.int32, device=device)

    def reset_lambdas(self) -> None:
        wp.launch(
            _reset_density_lambdas,
            dim=self.state.particle_count,
            inputs=[self.lambda_accum, self.delta_lambda],
            device=self.state.device,
        )

    def compute_densities(
        self,
        particle_mass: float,
        h: float,
        fluid_phase: int,
        solid_phase: int = -1,
        solid_particle_mass: float = 0.0,
        solid_density_scale: float = 0.0,
        rest_density: float = 1.0,
    ) -> None:
        wp.launch(
            _compute_densities,
            dim=self.state.particle_count,
            inputs=[
                self.grid.id,
                self.state.x,
                self.state.phase,
                self.state.density_support_scale,
                self.density,
                self.constraint_value,
                particle_mass,
                h,
                rest_density,
                fluid_phase,
                solid_phase,
                solid_particle_mass,
                solid_density_scale,
            ],
            device=self.state.device,
        )

    def compute_lambdas(
        self,
        dt: float,
        rest_density: float,
        particle_mass: float,
        h: float,
        compliance: float,
        damping_beta: float,
        fluid_phase: int,
        solid_phase: int,
        solid_particle_mass: float,
        solid_density_scale: float,
    ) -> None:
        wp.launch(
            _compute_density_lambdas,
            dim=self.state.particle_count,
            inputs=[
                self.grid.id,
                self.state.x,
                self.state.x_prev,
                self.state.inv_mass,
                self.state.phase,
                self.state.density_support_scale,
                self.density,
                self.constraint_value,
                self.lambda_accum,
                self.delta_lambda,
                dt,
                rest_density,
                particle_mass,
                h,
                compliance,
                damping_beta,
                fluid_phase,
                solid_phase,
                solid_particle_mass,
                solid_density_scale,
            ],
            device=self.state.device,
        )

    def compute_position_deltas(
        self,
        rest_density: float,
        particle_mass: float,
        h: float,
        fluid_phase: int,
        solid_phase: int,
        solid_particle_mass: float,
        solid_density_scale: float,
        artificial_pressure_k: float,
        artificial_pressure_delta_q: float,
    ) -> None:
        wp.launch(
            _clear_position_deltas,
            dim=self.state.particle_count,
            inputs=[self.position_delta, self.position_delta_count],
            device=self.state.device,
        )
        wp.launch(
            _compute_density_position_deltas,
            dim=self.state.particle_count,
            inputs=[
                self.grid.id,
                self.state.x,
                self.state.inv_mass,
                self.state.phase,
                self.state.density_support_scale,
                self.delta_lambda,
                self.position_delta,
                self.position_delta_count,
                rest_density,
                particle_mass,
                h,
                fluid_phase,
                solid_phase,
                solid_particle_mass,
                solid_density_scale,
                artificial_pressure_k,
                artificial_pressure_delta_q,
            ],
            device=self.state.device,
        )

    def apply_position_deltas(self, density_relaxation: float) -> None:
        wp.launch(
            _apply_density_position_deltas,
            dim=self.state.particle_count,
            inputs=[
                self.state.x,
                self.state.inv_mass,
                self.position_delta,
                self.position_delta_count,
                density_relaxation,
            ],
            device=self.state.device,
        )
