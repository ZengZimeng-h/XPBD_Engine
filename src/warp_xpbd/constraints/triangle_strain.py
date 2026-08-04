"""Block-XPBD triangular StVK strain constraints in NVIDIA Warp."""

from __future__ import annotations

import numpy as np
import warp as wp

from warp_xpbd.core.state import SimulationState


@wp.kernel
def _solve_triangle_color(
    x: wp.array(dtype=wp.vec3),
    x_prev: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=wp.float32),
    particle_a: wp.array(dtype=wp.int32),
    particle_b: wp.array(dtype=wp.int32),
    particle_c: wp.array(dtype=wp.int32),
    colors: wp.array(dtype=wp.int32),
    area: wp.array(dtype=wp.float32),
    rest_grad: wp.array(dtype=wp.vec2),
    compliance: wp.array(dtype=wp.mat33),
    damping_beta: wp.array(dtype=wp.float32),
    lambda_accum: wp.array(dtype=wp.vec3),
    color_index: wp.int32,
    dt: wp.float32,
):
    t = wp.tid()
    if colors[t] == color_index and area[t] > 1.0e-12:
        a = particle_a[t]
        b = particle_b[t]
        c = particle_c[t]
        ga = rest_grad[t * 3]
        gb = rest_grad[t * 3 + 1]
        gc = rest_grad[t * 3 + 2]
        f0 = x[a] * ga[0] + x[b] * gb[0] + x[c] * gc[0]
        f1 = x[a] * ga[1] + x[b] * gb[1] + x[c] * gc[1]
        value = wp.vec3(
            0.5 * (wp.dot(f0, f0) - 1.0),
            0.5 * (wp.dot(f1, f1) - 1.0),
            0.5 * wp.dot(f0, f1),
        )
        gax, gay = f0 * ga[0], f1 * ga[1]
        gbx, gby = f0 * gb[0], f1 * gb[1]
        gcx, gcy = f0 * gc[0], f1 * gc[1]
        gaxy = 0.5 * (f1 * ga[0] + f0 * ga[1])
        gbxy = 0.5 * (f1 * gb[0] + f0 * gb[1])
        gcxy = 0.5 * (f1 * gc[0] + f0 * gc[1])

        wa, wb, wc = inv_mass[a], inv_mass[b], inv_mass[c]
        # Rows are constraint components; these outer products form J W J^T.
        system = (
            wa * wp.mat33(
                wp.dot(gax, gax), wp.dot(gax, gay), wp.dot(gax, gaxy),
                wp.dot(gay, gax), wp.dot(gay, gay), wp.dot(gay, gaxy),
                wp.dot(gaxy, gax), wp.dot(gaxy, gay), wp.dot(gaxy, gaxy),
            )
            + wb * wp.mat33(
                wp.dot(gbx, gbx), wp.dot(gbx, gby), wp.dot(gbx, gbxy),
                wp.dot(gby, gbx), wp.dot(gby, gby), wp.dot(gby, gbxy),
                wp.dot(gbxy, gbx), wp.dot(gbxy, gby), wp.dot(gbxy, gbxy),
            )
            + wc * wp.mat33(
                wp.dot(gcx, gcx), wp.dot(gcx, gcy), wp.dot(gcx, gcxy),
                wp.dot(gcy, gcx), wp.dot(gcy, gcy), wp.dot(gcy, gcxy),
                wp.dot(gcxy, gcx), wp.dot(gcxy, gcy), wp.dot(gcxy, gcxy),
            )
        )
        da = x[a] - x_prev[a]
        db = x[b] - x_prev[b]
        dc = x[c] - x_prev[c]
        projected = (
            wp.vec3(wp.dot(gax, da), wp.dot(gay, da), wp.dot(gaxy, da))
            + wp.vec3(wp.dot(gbx, db), wp.dot(gby, db), wp.dot(gbxy, db))
            + wp.vec3(wp.dot(gcx, dc), wp.dot(gcy, dc), wp.dot(gcxy, dc))
        )

        alpha = compliance[t] / (dt * dt)
        gamma = alpha * (dt * damping_beta[t])
        identity = wp.identity(n=3, dtype=wp.float32)
        lhs = (identity + gamma) * system + alpha
        rhs = -value - alpha * lambda_accum[t] - gamma * projected
        if wp.abs(wp.determinant(lhs)) > 1.0e-12:
            dl = wp.inverse(lhs) * rhs
            if wa > 0.0:
                x[a] += wa * (gax * dl[0] + gay * dl[1] + gaxy * dl[2])
            if wb > 0.0:
                x[b] += wb * (gbx * dl[0] + gby * dl[1] + gbxy * dl[2])
            if wc > 0.0:
                x[c] += wc * (gcx * dl[0] + gcy * dl[1] + gcxy * dl[2])
            lambda_accum[t] += dl


class TriangleStrainConstraints:
    def __init__(
        self, max_triangles: int, state: SimulationState, color_count: int = 1
    ):
        self.max_triangles = int(max_triangles)
        self.state = state
        self.color_count = max(1, int(color_count))
        self.triangle_count = 0
        d = state.device
        self.particle_a = wp.zeros(max_triangles, dtype=wp.int32, device=d)
        self.particle_b = wp.zeros(max_triangles, dtype=wp.int32, device=d)
        self.particle_c = wp.zeros(max_triangles, dtype=wp.int32, device=d)
        self.color = wp.zeros(max_triangles, dtype=wp.int32, device=d)
        self.area = wp.zeros(max_triangles, dtype=wp.float32, device=d)
        self.rest_grad = wp.zeros(max_triangles * 3, dtype=wp.vec2, device=d)
        self.compliance = wp.zeros(max_triangles, dtype=wp.mat33, device=d)
        self.damping_beta = wp.zeros(max_triangles, dtype=wp.float32, device=d)
        self.lambda_accum = wp.zeros(max_triangles, dtype=wp.vec3, device=d)

    def upload(
        self,
        particle_a: np.ndarray,
        particle_b: np.ndarray,
        particle_c: np.ndarray,
        areas: np.ndarray,
        rest_gradients: np.ndarray,
        compliances: np.ndarray,
        colors: np.ndarray | None = None,
        damping_betas: np.ndarray | None = None,
    ) -> None:
        n = len(particle_a)
        if n > self.max_triangles:
            raise ValueError("too many triangle constraints")
        def pad(values: np.ndarray, shape: tuple[int, ...], dtype: np.dtype) -> np.ndarray:
            out = np.zeros(shape, dtype=dtype)
            out[:len(values)] = values
            return out
        if colors is None:
            colors = np.arange(n, dtype=np.int32) % self.color_count
        if damping_betas is None:
            damping_betas = np.zeros(n, dtype=np.float32)
        d = self.state.device
        self.particle_a = wp.array(pad(np.asarray(particle_a), (self.max_triangles,), np.int32), device=d)
        self.particle_b = wp.array(pad(np.asarray(particle_b), (self.max_triangles,), np.int32), device=d)
        self.particle_c = wp.array(pad(np.asarray(particle_c), (self.max_triangles,), np.int32), device=d)
        self.color = wp.array(pad(np.asarray(colors), (self.max_triangles,), np.int32), device=d)
        self.area = wp.array(pad(np.asarray(areas), (self.max_triangles,), np.float32), device=d)
        grads = pad(np.asarray(rest_gradients).reshape(n * 3, 2), (self.max_triangles * 3, 2), np.float32)
        self.rest_grad = wp.array(grads, dtype=wp.vec2, device=d)
        mats = pad(np.asarray(compliances), (self.max_triangles, 3, 3), np.float32)
        self.compliance = wp.array(mats, dtype=wp.mat33, device=d)
        self.damping_beta = wp.array(pad(np.asarray(damping_betas), (self.max_triangles,), np.float32), device=d)
        self.lambda_accum.zero_()
        self.triangle_count = n

    def clear(self) -> None:
        self.triangle_count = 0
        self.lambda_accum.zero_()

    def reset_lambdas(self) -> None:
        self.lambda_accum.zero_()

    def solve(self, dt: float) -> None:
        for color_index in range(self.color_count):
            wp.launch(
                _solve_triangle_color,
                dim=self.triangle_count,
                inputs=[
                    self.state.x, self.state.x_prev, self.state.inv_mass,
                    self.particle_a, self.particle_b, self.particle_c,
                    self.color, self.area, self.rest_grad, self.compliance,
                    self.damping_beta, self.lambda_accum, color_index, dt,
                ],
                device=self.state.device,
            )

    def count(self) -> int:
        return self.triangle_count
