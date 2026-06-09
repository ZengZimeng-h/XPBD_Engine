"""XPBD tetrahedral FEM strain constraints."""

import taichi as ti

from xpbd.core.state import SimulationState


@ti.data_oriented
class TetrahedralStrainConstraints:
    """Block XPBD constraints for 3D tetrahedral StVK FEM elements.

    This is the 3D counterpart of ``TriangleStrainConstraints``. Each
    tetrahedron uses the Green strain vector

        C(x) = [E_xx, E_yy, E_zz, E_xy, E_xz, E_yz],

    and solves the XPBD compliant block update locally. Graph colors preserve
    Gauss-Seidel semantics while allowing CUDA-parallel processing inside each
    color batch.
    """

    def __init__(
        self,
        max_tetrahedra: int,
        state: SimulationState,
        color_count: int = 1,
    ):
        self.max_tetrahedra = int(max_tetrahedra)
        self.state = state
        self.color_count = max(1, int(color_count))
        self.tetrahedron_count = ti.field(dtype=ti.i32, shape=())
        self.particle_a = ti.field(dtype=ti.i32, shape=self.max_tetrahedra)
        self.particle_b = ti.field(dtype=ti.i32, shape=self.max_tetrahedra)
        self.particle_c = ti.field(dtype=ti.i32, shape=self.max_tetrahedra)
        self.particle_d = ti.field(dtype=ti.i32, shape=self.max_tetrahedra)
        self.color = ti.field(dtype=ti.i32, shape=self.max_tetrahedra)
        self.volume = ti.field(dtype=ti.f32, shape=self.max_tetrahedra)
        self.rest_grad = ti.Vector.field(
            3,
            dtype=ti.f32,
            shape=(self.max_tetrahedra, 4),
        )
        self.compliance = ti.Matrix.field(
            6,
            6,
            dtype=ti.f32,
            shape=self.max_tetrahedra,
        )
        self.damping_beta = ti.field(dtype=ti.f32, shape=self.max_tetrahedra)
        self.lambda_accum = ti.Vector.field(
            6,
            dtype=ti.f32,
            shape=self.max_tetrahedra,
        )

    @ti.kernel
    def clear(self):
        self.tetrahedron_count[None] = 0
        zero3 = ti.Vector([0.0, 0.0, 0.0])
        zero6 = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        zero66 = ti.Matrix(
            [
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            ti.f32,
        )
        for t in range(self.max_tetrahedra):
            self.particle_a[t] = 0
            self.particle_b[t] = 0
            self.particle_c[t] = 0
            self.particle_d[t] = 0
            self.color[t] = 0
            self.volume[t] = 0.0
            self.compliance[t] = zero66
            self.damping_beta[t] = 0.0
            self.lambda_accum[t] = zero6
            for local in ti.static(range(4)):
                self.rest_grad[t, local] = zero3

    @ti.kernel
    def reset_lambdas(self):
        count = self.tetrahedron_count[None]
        zero = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        for t in range(self.max_tetrahedra):
            if t < count:
                self.lambda_accum[t] = zero

    def solve(self, dt: float) -> None:
        for color_index in range(self.color_count):
            self._solve_color(dt, color_index)

    @ti.func
    def _particle_jacobian(
        self,
        grad_n: ti.template(),
        f0: ti.template(),
        f1: ti.template(),
        f2: ti.template(),
    ):
        grad_x = f0 * grad_n[0]
        grad_y = f1 * grad_n[1]
        grad_z = f2 * grad_n[2]
        grad_xy = 0.5 * (f1 * grad_n[0] + f0 * grad_n[1])
        grad_xz = 0.5 * (f2 * grad_n[0] + f0 * grad_n[2])
        grad_yz = 0.5 * (f2 * grad_n[1] + f1 * grad_n[2])
        return ti.Matrix(
            [
                [grad_x[0], grad_x[1], grad_x[2]],
                [grad_y[0], grad_y[1], grad_y[2]],
                [grad_z[0], grad_z[1], grad_z[2]],
                [grad_xy[0], grad_xy[1], grad_xy[2]],
                [grad_xz[0], grad_xz[1], grad_xz[2]],
                [grad_yz[0], grad_yz[1], grad_yz[2]],
            ],
            ti.f32,
        )

    @ti.func
    def _solve6(self, system: ti.template(), rhs: ti.template()):
        a = system
        b = rhs
        valid = 1
        for k in ti.static(range(6)):
            pivot = a[k, k]
            safe_pivot = pivot
            if ti.abs(pivot) < 1.0e-10:
                safe_pivot = 1.0
                valid = 0
            inv_pivot = 1.0 / safe_pivot
            for j in ti.static(range(6)):
                a[k, j] *= inv_pivot
            b[k] *= inv_pivot

            for i in ti.static(range(6)):
                if ti.static(i != k):
                    factor = a[i, k]
                    for j in ti.static(range(6)):
                        a[i, j] -= factor * a[k, j]
                    b[i] -= factor * b[k]
        return b, valid

    @ti.func
    def _accumulate_system(
        self,
        system: ti.template(),
        w: ti.f32,
        jacobian: ti.template(),
    ):
        if w > 0.0:
            system += w * jacobian @ jacobian.transpose()
        return system

    @ti.func
    def _accumulate_projected_displacement(
        self,
        projected: ti.template(),
        displacement: ti.template(),
        jacobian: ti.template(),
    ):
        projected += jacobian @ displacement
        return projected

    @ti.func
    def _apply_correction(
        self,
        particle: ti.i32,
        w: ti.f32,
        delta_lambda: ti.template(),
        jacobian: ti.template(),
    ):
        if w > 0.0:
            self.state.x[particle] += w * (jacobian.transpose() @ delta_lambda)

    @ti.func
    def _solve_tetrahedron_if_color(self, t: ti.i32, dt: ti.f32, color_index: ti.i32):
        count = self.tetrahedron_count[None]
        identity = ti.Matrix(
            [
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            ],
            ti.f32,
        )

        if t < count and self.color[t] == color_index and self.volume[t] > 1.0e-12:
            a = self.particle_a[t]
            b = self.particle_b[t]
            c = self.particle_c[t]
            d = self.particle_d[t]
            pa = self.state.x[a]
            pb = self.state.x[b]
            pc = self.state.x[c]
            pd = self.state.x[d]
            wa = self.state.inv_mass[a]
            wb = self.state.inv_mass[b]
            wc = self.state.inv_mass[c]
            wd = self.state.inv_mass[d]

            ga = self.rest_grad[t, 0]
            gb = self.rest_grad[t, 1]
            gc = self.rest_grad[t, 2]
            gd = self.rest_grad[t, 3]
            f0 = pa * ga[0] + pb * gb[0] + pc * gc[0] + pd * gd[0]
            f1 = pa * ga[1] + pb * gb[1] + pc * gc[1] + pd * gd[1]
            f2 = pa * ga[2] + pb * gb[2] + pc * gc[2] + pd * gd[2]

            constraint_value = ti.Vector(
                [
                    0.5 * (f0.dot(f0) - 1.0),
                    0.5 * (f1.dot(f1) - 1.0),
                    0.5 * (f2.dot(f2) - 1.0),
                    0.5 * f0.dot(f1),
                    0.5 * f0.dot(f2),
                    0.5 * f1.dot(f2),
                ]
            )

            ja = self._particle_jacobian(ga, f0, f1, f2)
            jb = self._particle_jacobian(gb, f0, f1, f2)
            jc = self._particle_jacobian(gc, f0, f1, f2)
            jd = self._particle_jacobian(gd, f0, f1, f2)

            grad_system = ti.Matrix(
                [
                    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                ],
                ti.f32,
            )
            grad_system = self._accumulate_system(grad_system, wa, ja)
            grad_system = self._accumulate_system(grad_system, wb, jb)
            grad_system = self._accumulate_system(grad_system, wc, jc)
            grad_system = self._accumulate_system(grad_system, wd, jd)

            alpha = self.compliance[t] / (dt * dt)
            gamma = alpha * (dt * self.damping_beta[t])
            projected_displacement = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            projected_displacement = self._accumulate_projected_displacement(
                projected_displacement,
                self.state.x[a] - self.state.x_prev[a],
                ja,
            )
            projected_displacement = self._accumulate_projected_displacement(
                projected_displacement,
                self.state.x[b] - self.state.x_prev[b],
                jb,
            )
            projected_displacement = self._accumulate_projected_displacement(
                projected_displacement,
                self.state.x[c] - self.state.x_prev[c],
                jc,
            )
            projected_displacement = self._accumulate_projected_displacement(
                projected_displacement,
                self.state.x[d] - self.state.x_prev[d],
                jd,
            )

            system = (identity + gamma) @ grad_system + alpha
            rhs = (
                -constraint_value
                - alpha @ self.lambda_accum[t]
                - gamma @ projected_displacement
            )

            delta_lambda, valid = self._solve6(system, rhs)
            if valid == 1:
                self._apply_correction(a, wa, delta_lambda, ja)
                self._apply_correction(b, wb, delta_lambda, jb)
                self._apply_correction(c, wc, delta_lambda, jc)
                self._apply_correction(d, wd, delta_lambda, jd)
                self.lambda_accum[t] += delta_lambda

    @ti.kernel
    def _solve_color(self, dt: ti.f32, color_index: ti.i32):
        for t in range(self.max_tetrahedra):
            self._solve_tetrahedron_if_color(t, dt, color_index)

    def count(self) -> int:
        return int(self.tetrahedron_count[None])
