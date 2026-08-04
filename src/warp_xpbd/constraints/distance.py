"""Compliant XPBD distance constraints on NVIDIA Warp CUDA arrays."""

from __future__ import annotations

import numpy as np
import warp as wp

from warp_xpbd.core.state import SimulationState


@wp.kernel
def _solve_distance_color(
    x: wp.array(dtype=wp.vec3),
    x_prev: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=wp.float32),
    particle_i: wp.array(dtype=wp.int32),
    particle_j: wp.array(dtype=wp.int32),
    colors: wp.array(dtype=wp.int32),
    rest_length: wp.array(dtype=wp.float32),
    compliance: wp.array(dtype=wp.float32),
    damping_beta: wp.array(dtype=wp.float32),
    lambda_accum: wp.array(dtype=wp.float32),
    color_index: wp.int32,
    dt: wp.float32,
):
    c = wp.tid()
    if colors[c] == color_index:
        i = particle_i[c]
        j = particle_j[c]
        delta = x[i] - x[j]
        squared_length = wp.dot(delta, delta)

        if squared_length > 1.0e-8:
            length = wp.sqrt(squared_length)
            grad_i = delta / length
            constraint_value = length - rest_length[c]
            alpha_tilde = compliance[c] / (dt * dt)
            beta_tilde = dt * dt * damping_beta[c]
            gamma = alpha_tilde * beta_tilde / dt
            grad_dot_dx = wp.dot(
                grad_i, (x[i] - x_prev[i]) - (x[j] - x_prev[j])
            )
            wi = inv_mass[i]
            wj = inv_mass[j]
            denominator = (1.0 + gamma) * (wi + wj) + alpha_tilde

            if denominator > 0.0:
                # XPBD Sec. 5, Eq. 26. Launching one graph color at a time
                # preserves the Taichi backend's parallel Gauss-Seidel update:
                # no two threads in one launch write the same particle.
                delta_lambda = (
                    -constraint_value
                    - alpha_tilde * lambda_accum[c]
                    - gamma * grad_dot_dx
                ) / denominator
                correction = grad_i * delta_lambda
                x[i] = x[i] + wi * correction
                x[j] = x[j] - wj * correction
                lambda_accum[c] = lambda_accum[c] + delta_lambda


class DistanceConstraints:
    def __init__(
        self,
        max_constraints: int,
        state: SimulationState,
        color_count: int = 2,
    ):
        if max_constraints < 1:
            raise ValueError("max_constraints must be at least 1")
        self.max_constraints = int(max_constraints)
        self.state = state
        self.color_count = max(1, int(color_count))
        self.constraint_count = 0
        device = state.device
        self.particle_i = wp.zeros(max_constraints, dtype=wp.int32, device=device)
        self.particle_j = wp.zeros(max_constraints, dtype=wp.int32, device=device)
        self.color = wp.zeros(max_constraints, dtype=wp.int32, device=device)
        self.rest_length = wp.zeros(max_constraints, dtype=wp.float32, device=device)
        self.compliance = wp.zeros(max_constraints, dtype=wp.float32, device=device)
        self.damping_beta = wp.zeros(
            max_constraints, dtype=wp.float32, device=device
        )
        self.lambda_accum = wp.zeros(
            max_constraints, dtype=wp.float32, device=device
        )

    def upload(
        self,
        particle_i: np.ndarray,
        particle_j: np.ndarray,
        rest_lengths: np.ndarray,
        compliances: np.ndarray,
        colors: np.ndarray | None = None,
        damping_betas: np.ndarray | None = None,
    ) -> None:
        particle_i = np.asarray(particle_i, dtype=np.int32)
        particle_j = np.asarray(particle_j, dtype=np.int32)
        rest_lengths = np.asarray(rest_lengths, dtype=np.float32)
        compliances = np.asarray(compliances, dtype=np.float32)
        count = len(particle_i)
        if count > self.max_constraints:
            raise ValueError("too many constraints for DistanceConstraints capacity")
        if any(len(values) != count for values in (particle_j, rest_lengths, compliances)):
            raise ValueError("distance constraint arrays must have matching lengths")

        if colors is None:
            colors = np.arange(count, dtype=np.int32) % self.color_count
        else:
            colors = np.asarray(colors, dtype=np.int32)
        if colors.shape != (count,):
            raise ValueError("colors must have shape (n,)")
        if count and (colors.min() < 0 or colors.max() >= self.color_count):
            raise ValueError("constraint color is outside configured color_count")

        if damping_betas is None:
            damping_betas = np.zeros(count, dtype=np.float32)
        else:
            damping_betas = np.asarray(damping_betas, dtype=np.float32)
        if damping_betas.shape != (count,):
            raise ValueError("damping_betas must have shape (n,)")

        def padded(values: np.ndarray, dtype: np.dtype) -> np.ndarray:
            result = np.zeros(self.max_constraints, dtype=dtype)
            result[:count] = values
            return result

        device = self.state.device
        self.particle_i = wp.array(padded(particle_i, np.int32), device=device)
        self.particle_j = wp.array(padded(particle_j, np.int32), device=device)
        self.color = wp.array(padded(colors, np.int32), device=device)
        self.rest_length = wp.array(padded(rest_lengths, np.float32), device=device)
        self.compliance = wp.array(padded(compliances, np.float32), device=device)
        self.damping_beta = wp.array(
            padded(damping_betas, np.float32), device=device
        )
        self.lambda_accum.zero_()
        self.constraint_count = count

    def reset_lambdas(self) -> None:
        self.lambda_accum.zero_()

    def solve(self, dt: float) -> None:
        for color_index in range(self.color_count):
            wp.launch(
                _solve_distance_color,
                dim=self.constraint_count,
                inputs=[
                    self.state.x,
                    self.state.x_prev,
                    self.state.inv_mass,
                    self.particle_i,
                    self.particle_j,
                    self.color,
                    self.rest_length,
                    self.compliance,
                    self.damping_beta,
                    self.lambda_accum,
                    color_index,
                    dt,
                ],
                device=self.state.device,
            )

    def count(self) -> int:
        return self.constraint_count
