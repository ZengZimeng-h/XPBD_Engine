"""XPBD triangular FEM strain constraints."""

import taichi as ti

from xpbd.core.state import SimulationState


@ti.data_oriented
class TriangleStrainConstraints:
    """Block XPBD constraints for 2D triangular StVK FEM elements.

    XPBD Sec. 6.3 models a cantilever beam by treating each triangular FEM
    element's strain vector as the constraint function. This class implements
    the corresponding 3-component compliant constraint,

        C(x) = [E_xx, E_yy, E_xy],

    with a 3x3 compliance matrix. Graph colors preserve the paper's
    Gauss-Seidel update while avoiding parallel CUDA writes to the same
    particle inside a color batch.
    """

    def __init__(
        self,
        max_triangles: int,
        state: SimulationState,
        color_count: int = 1,
    ):
        self.max_triangles = int(max_triangles)
        self.state = state
        self.color_count = max(1, int(color_count))
        self.triangle_count = ti.field(dtype=ti.i32, shape=())
        self.particle_a = ti.field(dtype=ti.i32, shape=self.max_triangles)
        self.particle_b = ti.field(dtype=ti.i32, shape=self.max_triangles)
        self.particle_c = ti.field(dtype=ti.i32, shape=self.max_triangles)
        self.color = ti.field(dtype=ti.i32, shape=self.max_triangles)
        self.area = ti.field(dtype=ti.f32, shape=self.max_triangles)
        self.rest_grad = ti.Vector.field(
            2,
            dtype=ti.f32,
            shape=(self.max_triangles, 3),
        )
        self.compliance = ti.Matrix.field(
            3,
            3,
            dtype=ti.f32,
            shape=self.max_triangles,
        )
        self.damping_beta = ti.field(dtype=ti.f32, shape=self.max_triangles)
        self.lambda_accum = ti.Vector.field(
            3,
            dtype=ti.f32,
            shape=self.max_triangles,
        )

    @ti.kernel
    def clear(self):
        self.triangle_count[None] = 0
        zero2 = ti.Vector([0.0, 0.0])
        zero3 = ti.Vector([0.0, 0.0, 0.0])
        zero33 = ti.Matrix(
            [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ],
            ti.f32,
        )
        for t in range(self.max_triangles):
            self.particle_a[t] = 0
            self.particle_b[t] = 0
            self.particle_c[t] = 0
            self.color[t] = 0
            self.area[t] = 0.0
            self.compliance[t] = zero33
            self.damping_beta[t] = 0.0
            self.lambda_accum[t] = zero3
            for local in ti.static(range(3)):
                self.rest_grad[t, local] = zero2

    @ti.kernel
    def reset_lambdas(self):
        count = self.triangle_count[None]
        zero = ti.Vector([0.0, 0.0, 0.0])
        for t in range(self.max_triangles):
            if t < count:
                self.lambda_accum[t] = zero

    def solve(self, dt: float) -> None:
        for color_index in range(self.color_count):
            self._solve_color(dt, color_index)

    @ti.func
    def _accumulate_system(
        self,
        system: ti.template(),
        w: ti.f32,
        grad_x: ti.template(),
        grad_y: ti.template(),
        grad_xy: ti.template(),
    ):
        system[0, 0] += w * grad_x.dot(grad_x)
        system[0, 1] += w * grad_x.dot(grad_y)
        system[0, 2] += w * grad_x.dot(grad_xy)
        system[1, 0] += w * grad_y.dot(grad_x)
        system[1, 1] += w * grad_y.dot(grad_y)
        system[1, 2] += w * grad_y.dot(grad_xy)
        system[2, 0] += w * grad_xy.dot(grad_x)
        system[2, 1] += w * grad_xy.dot(grad_y)
        system[2, 2] += w * grad_xy.dot(grad_xy)
        return system

    @ti.func
    def _accumulate_projected_displacement(
        self,
        projected: ti.template(),
        displacement: ti.template(),
        grad_x: ti.template(),
        grad_y: ti.template(),
        grad_xy: ti.template(),
    ):
        projected[0] += grad_x.dot(displacement)
        projected[1] += grad_y.dot(displacement)
        projected[2] += grad_xy.dot(displacement)
        return projected

    @ti.func
    def _apply_correction(
        self,
        particle: ti.i32,
        w: ti.f32,
        delta_lambda: ti.template(),
        grad_x: ti.template(),
        grad_y: ti.template(),
        grad_xy: ti.template(),
    ):
        if w > 0.0:
            correction = (
                grad_x * delta_lambda[0]
                + grad_y * delta_lambda[1]
                + grad_xy * delta_lambda[2]
            )
            self.state.x[particle] += w * correction

    @ti.kernel
    def _solve_color(self, dt: ti.f32, color_index: ti.i32):
        count = self.triangle_count[None]
        identity = ti.Matrix(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            ti.f32,
        )

        for t in range(self.max_triangles):
            if t < count and self.color[t] == color_index and self.area[t] > 1.0e-12:
                a = self.particle_a[t]
                b = self.particle_b[t]
                c = self.particle_c[t]
                pa = self.state.x[a]
                pb = self.state.x[b]
                pc = self.state.x[c]
                wa = self.state.inv_mass[a]
                wb = self.state.inv_mass[b]
                wc = self.state.inv_mass[c]

                ga = self.rest_grad[t, 0]
                gb = self.rest_grad[t, 1]
                gc = self.rest_grad[t, 2]
                f0 = pa * ga[0] + pb * gb[0] + pc * gc[0]
                f1 = pa * ga[1] + pb * gb[1] + pc * gc[1]

                constraint_value = ti.Vector(
                    [
                        0.5 * (f0.dot(f0) - 1.0),
                        0.5 * (f1.dot(f1) - 1.0),
                        0.5 * f0.dot(f1),
                    ]
                )

                grad_ax = f0 * ga[0]
                grad_ay = f1 * ga[1]
                grad_axy = 0.5 * (f1 * ga[0] + f0 * ga[1])
                grad_bx = f0 * gb[0]
                grad_by = f1 * gb[1]
                grad_bxy = 0.5 * (f1 * gb[0] + f0 * gb[1])
                grad_cx = f0 * gc[0]
                grad_cy = f1 * gc[1]
                grad_cxy = 0.5 * (f1 * gc[0] + f0 * gc[1])

                grad_system = ti.Matrix(
                    [
                        [0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0],
                    ],
                    ti.f32,
                )
                grad_system = self._accumulate_system(
                    grad_system,
                    wa,
                    grad_ax,
                    grad_ay,
                    grad_axy,
                )
                grad_system = self._accumulate_system(
                    grad_system,
                    wb,
                    grad_bx,
                    grad_by,
                    grad_bxy,
                )
                grad_system = self._accumulate_system(
                    grad_system,
                    wc,
                    grad_cx,
                    grad_cy,
                    grad_cxy,
                )

                alpha = self.compliance[t] / (dt * dt)
                gamma = alpha * (dt * self.damping_beta[t])
                projected_displacement = ti.Vector([0.0, 0.0, 0.0])
                projected_displacement = self._accumulate_projected_displacement(
                    projected_displacement,
                    self.state.x[a] - self.state.x_prev[a],
                    grad_ax,
                    grad_ay,
                    grad_axy,
                )
                projected_displacement = self._accumulate_projected_displacement(
                    projected_displacement,
                    self.state.x[b] - self.state.x_prev[b],
                    grad_bx,
                    grad_by,
                    grad_bxy,
                )
                projected_displacement = self._accumulate_projected_displacement(
                    projected_displacement,
                    self.state.x[c] - self.state.x_prev[c],
                    grad_cx,
                    grad_cy,
                    grad_cxy,
                )

                system = (identity + gamma) @ grad_system + alpha
                rhs = (
                    -constraint_value
                    - alpha @ self.lambda_accum[t]
                    - gamma @ projected_displacement
                )

                determinant = system.determinant()
                if ti.abs(determinant) > 1.0e-12:
                    delta_lambda = ti.math.inverse(system) @ rhs
                    self._apply_correction(
                        a,
                        wa,
                        delta_lambda,
                        grad_ax,
                        grad_ay,
                        grad_axy,
                    )
                    self._apply_correction(
                        b,
                        wb,
                        delta_lambda,
                        grad_bx,
                        grad_by,
                        grad_bxy,
                    )
                    self._apply_correction(
                        c,
                        wc,
                        delta_lambda,
                        grad_cx,
                        grad_cy,
                        grad_cxy,
                    )
                    self.lambda_accum[t] += delta_lambda

    def count(self) -> int:
        return int(self.triangle_count[None])
