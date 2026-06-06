"""UPP shape-matching constraints for particle rigid and soft bodies."""

import taichi as ti

from xpbd.core.state import SimulationState


@ti.data_oriented
class ShapeMatchingConstraints:
    """One shape-matching group per sampled asset.

    Unified Particle Physics Sec. 5 represents non-convex rigid bodies as
    particles plus a shape-matching constraint. This projection is intentionally
    implemented in the UPP form, not as a scalar XPBD lambda constraint: each
    group computes the best-fit rotation from rest offsets to current offsets
    and pulls dynamic particles toward the rotated rest shape. Stiffness 1.0 is
    the rigid projection; lower values provide the small-deformation behavior
    discussed in UPP Sec. 5.3.
    """

    def __init__(
        self,
        *,
        max_groups: int,
        max_particles_per_group: int,
        state: SimulationState,
    ):
        self.max_groups = int(max_groups)
        self.max_particles_per_group = int(max_particles_per_group)
        self.state = state
        self.group_count = ti.field(dtype=ti.i32, shape=())
        self.group_start = ti.field(dtype=ti.i32, shape=self.max_groups)
        self.group_particle_count = ti.field(dtype=ti.i32, shape=self.max_groups)
        self.stiffness = ti.field(dtype=ti.f32, shape=self.max_groups)
        self.rest_local = ti.Vector.field(3, dtype=ti.f32, shape=self.state.max_particles)

    @ti.kernel
    def clear(self):
        self.group_count[None] = 0
        zero = ti.Vector([0.0, 0.0, 0.0])
        for g in range(self.max_groups):
            self.group_start[g] = 0
            self.group_particle_count[g] = 0
            self.stiffness[g] = 0.0
        for i in range(self.state.max_particles):
            self.rest_local[i] = zero

    def solve(self) -> None:
        self._solve_groups()

    @ti.kernel
    def _solve_groups(self):
        group_count = self.group_count[None]

        for g in range(self.max_groups):
            if g < group_count:
                start = self.group_start[g]
                count = self.group_particle_count[g]
                stiffness = ti.min(ti.max(self.stiffness[g], 0.0), 1.0)

                center = ti.Vector([0.0, 0.0, 0.0])
                for local_i in range(self.max_particles_per_group):
                    if local_i < count:
                        center += self.state.x[start + local_i]

                if count > 0:
                    center /= ti.cast(count, ti.f32)

                covariance = ti.Matrix(
                    [
                        [0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0],
                    ],
                    ti.f32,
                )
                for local_i in range(self.max_particles_per_group):
                    if local_i < count:
                        i = start + local_i
                        p = self.state.x[i] - center
                        q = self.rest_local[i]
                        covariance[0, 0] += p[0] * q[0]
                        covariance[0, 1] += p[0] * q[1]
                        covariance[0, 2] += p[0] * q[2]
                        covariance[1, 0] += p[1] * q[0]
                        covariance[1, 1] += p[1] * q[1]
                        covariance[1, 2] += p[1] * q[2]
                        covariance[2, 0] += p[2] * q[0]
                        covariance[2, 1] += p[2] * q[1]
                        covariance[2, 2] += p[2] * q[2]

                rotation, _ = ti.polar_decompose(covariance, ti.f32)
                for local_i in range(self.max_particles_per_group):
                    if local_i < count:
                        i = start + local_i
                        if self.state.inv_mass[i] > 0.0:
                            goal = center + rotation @ self.rest_local[i]
                            self.state.x[i] += stiffness * (goal - self.state.x[i])

    def count(self) -> int:
        return int(self.group_count[None])
