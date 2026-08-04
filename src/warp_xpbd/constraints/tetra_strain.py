"""Block-XPBD tetrahedral StVK strain constraints in NVIDIA Warp."""

from __future__ import annotations

import numpy as np
import warp as wp

from warp_xpbd.core.state import SimulationState


mat63f = wp.types.matrix(shape=(6, 3), dtype=wp.float32)


@wp.func
def _tetra_jacobian(
    grad_n: wp.vec3, f0: wp.vec3, f1: wp.vec3, f2: wp.vec3
) -> mat63f:
    gx = f0 * grad_n[0]
    gy = f1 * grad_n[1]
    gz = f2 * grad_n[2]
    gxy = 0.5 * (f1 * grad_n[0] + f0 * grad_n[1])
    gxz = 0.5 * (f2 * grad_n[0] + f0 * grad_n[2])
    gyz = 0.5 * (f2 * grad_n[1] + f1 * grad_n[2])
    return mat63f(
        gx[0], gx[1], gx[2],
        gy[0], gy[1], gy[2],
        gz[0], gz[1], gz[2],
        gxy[0], gxy[1], gxy[2],
        gxz[0], gxz[1], gxz[2],
        gyz[0], gyz[1], gyz[2],
    )


@wp.func
def _solve6(
    system: wp.spatial_matrixf, rhs: wp.spatial_vectorf
) -> tuple[wp.spatial_vectorf, int]:
    a = system
    b = rhs
    valid = int(1)
    for k in range(6):
        pivot = a[k, k]
        safe_pivot = pivot
        if wp.abs(pivot) < 1.0e-10:
            safe_pivot = 1.0
            valid = 0
        inv_pivot = 1.0 / safe_pivot
        for j in range(6):
            a[k, j] = a[k, j] * inv_pivot
        b[k] = b[k] * inv_pivot
        for i in range(6):
            if i != k:
                factor = a[i, k]
                for j in range(6):
                    a[i, j] = a[i, j] - factor * a[k, j]
                b[i] = b[i] - factor * b[k]
    return b, valid


@wp.kernel
def _solve_tetra_color(
    x: wp.array(dtype=wp.vec3),
    x_prev: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=wp.float32),
    particle_a: wp.array(dtype=wp.int32),
    particle_b: wp.array(dtype=wp.int32),
    particle_c: wp.array(dtype=wp.int32),
    particle_d: wp.array(dtype=wp.int32),
    colors: wp.array(dtype=wp.int32),
    volume: wp.array(dtype=wp.float32),
    rest_grad: wp.array(dtype=wp.vec3),
    compliance: wp.array(dtype=wp.spatial_matrixf),
    damping_beta: wp.array(dtype=wp.float32),
    lambda_accum: wp.array(dtype=wp.spatial_vectorf),
    color_index: wp.int32,
    dt: wp.float32,
):
    t = wp.tid()
    if colors[t] == color_index and volume[t] > 1.0e-12:
        a, b, c, d = particle_a[t], particle_b[t], particle_c[t], particle_d[t]
        ga = rest_grad[t * 4]
        gb = rest_grad[t * 4 + 1]
        gc = rest_grad[t * 4 + 2]
        gd = rest_grad[t * 4 + 3]
        f0 = x[a] * ga[0] + x[b] * gb[0] + x[c] * gc[0] + x[d] * gd[0]
        f1 = x[a] * ga[1] + x[b] * gb[1] + x[c] * gc[1] + x[d] * gd[1]
        f2 = x[a] * ga[2] + x[b] * gb[2] + x[c] * gc[2] + x[d] * gd[2]
        value = wp.spatial_vectorf(
            0.5 * (wp.dot(f0, f0) - 1.0),
            0.5 * (wp.dot(f1, f1) - 1.0),
            0.5 * (wp.dot(f2, f2) - 1.0),
            0.5 * wp.dot(f0, f1),
            0.5 * wp.dot(f0, f2),
            0.5 * wp.dot(f1, f2),
        )
        ja = _tetra_jacobian(ga, f0, f1, f2)
        jb = _tetra_jacobian(gb, f0, f1, f2)
        jc = _tetra_jacobian(gc, f0, f1, f2)
        jd = _tetra_jacobian(gd, f0, f1, f2)
        wa, wb, wc, wd = inv_mass[a], inv_mass[b], inv_mass[c], inv_mass[d]
        grad_system = (
            wa * ja * wp.transpose(ja)
            + wb * jb * wp.transpose(jb)
            + wc * jc * wp.transpose(jc)
            + wd * jd * wp.transpose(jd)
        )
        projected = (
            ja * (x[a] - x_prev[a])
            + jb * (x[b] - x_prev[b])
            + jc * (x[c] - x_prev[c])
            + jd * (x[d] - x_prev[d])
        )
        alpha = compliance[t] / (dt * dt)
        gamma = alpha * (dt * damping_beta[t])
        identity = wp.identity(n=6, dtype=wp.float32)
        system = (identity + gamma) * grad_system + alpha
        rhs = -value - alpha * lambda_accum[t] - gamma * projected
        dl, valid = _solve6(system, rhs)
        if valid == 1:
            if wa > 0.0:
                x[a] += wa * wp.transpose(ja) * dl
            if wb > 0.0:
                x[b] += wb * wp.transpose(jb) * dl
            if wc > 0.0:
                x[c] += wc * wp.transpose(jc) * dl
            if wd > 0.0:
                x[d] += wd * wp.transpose(jd) * dl
            lambda_accum[t] += dl


class TetrahedralStrainConstraints:
    def __init__(
        self, max_tetrahedra: int, state: SimulationState, color_count: int = 1
    ):
        self.max_tetrahedra = int(max_tetrahedra)
        self.state = state
        self.color_count = max(1, int(color_count))
        self.tetrahedron_count = 0
        device = state.device
        self.particle_a = wp.zeros(max_tetrahedra, dtype=wp.int32, device=device)
        self.particle_b = wp.zeros(max_tetrahedra, dtype=wp.int32, device=device)
        self.particle_c = wp.zeros(max_tetrahedra, dtype=wp.int32, device=device)
        self.particle_d = wp.zeros(max_tetrahedra, dtype=wp.int32, device=device)
        self.color = wp.zeros(max_tetrahedra, dtype=wp.int32, device=device)
        self.volume = wp.zeros(max_tetrahedra, dtype=wp.float32, device=device)
        self.rest_grad = wp.zeros(max_tetrahedra * 4, dtype=wp.vec3, device=device)
        self.compliance = wp.zeros(
            max_tetrahedra, dtype=wp.spatial_matrixf, device=device
        )
        self.damping_beta = wp.zeros(
            max_tetrahedra, dtype=wp.float32, device=device
        )
        self.lambda_accum = wp.zeros(
            max_tetrahedra, dtype=wp.spatial_vectorf, device=device
        )

    def upload(
        self,
        particle_a: np.ndarray,
        particle_b: np.ndarray,
        particle_c: np.ndarray,
        particle_d: np.ndarray,
        volumes: np.ndarray,
        rest_gradients: np.ndarray,
        compliances: np.ndarray,
        colors: np.ndarray | None = None,
        damping_betas: np.ndarray | None = None,
    ) -> None:
        count = len(particle_a)
        if count > self.max_tetrahedra:
            raise ValueError("too many tetrahedral constraints")

        def pad(values: np.ndarray, shape: tuple[int, ...], dtype: np.dtype) -> np.ndarray:
            result = np.zeros(shape, dtype=dtype)
            result[: len(values)] = values
            return result

        if colors is None:
            colors = np.arange(count, dtype=np.int32) % self.color_count
        if damping_betas is None:
            damping_betas = np.zeros(count, dtype=np.float32)
        device = self.state.device
        for name, values in (
            ("particle_a", particle_a),
            ("particle_b", particle_b),
            ("particle_c", particle_c),
            ("particle_d", particle_d),
            ("color", colors),
        ):
            setattr(
                self,
                name,
                wp.array(
                    pad(np.asarray(values), (self.max_tetrahedra,), np.int32),
                    device=device,
                ),
            )
        self.volume = wp.array(
            pad(np.asarray(volumes), (self.max_tetrahedra,), np.float32),
            device=device,
        )
        gradients = pad(
            np.asarray(rest_gradients).reshape(count * 4, 3),
            (self.max_tetrahedra * 4, 3),
            np.float32,
        )
        self.rest_grad = wp.array(gradients, dtype=wp.vec3, device=device)
        matrices = pad(
            np.asarray(compliances),
            (self.max_tetrahedra, 6, 6),
            np.float32,
        )
        self.compliance = wp.array(
            matrices, dtype=wp.spatial_matrixf, device=device
        )
        self.damping_beta = wp.array(
            pad(np.asarray(damping_betas), (self.max_tetrahedra,), np.float32),
            device=device,
        )
        self.lambda_accum.zero_()
        self.tetrahedron_count = count

    def clear(self) -> None:
        self.tetrahedron_count = 0
        self.lambda_accum.zero_()

    def reset_lambdas(self) -> None:
        self.lambda_accum.zero_()

    def solve(self, dt: float) -> None:
        for color_index in range(self.color_count):
            wp.launch(
                _solve_tetra_color,
                dim=self.tetrahedron_count,
                inputs=[
                    self.state.x,
                    self.state.x_prev,
                    self.state.inv_mass,
                    self.particle_a,
                    self.particle_b,
                    self.particle_c,
                    self.particle_d,
                    self.color,
                    self.volume,
                    self.rest_grad,
                    self.compliance,
                    self.damping_beta,
                    self.lambda_accum,
                    color_index,
                    dt,
                ],
                device=self.state.device,
            )

    def count(self) -> int:
        return self.tetrahedron_count
