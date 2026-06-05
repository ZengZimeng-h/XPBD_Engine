"""Primitive position constraints for early collision tests."""

import taichi as ti

from xpbd.core.state import SimulationState


@ti.data_oriented
class BoxBoundary:
    """Hard particle-box projection used as a temporary contact constraint.

    This is a simple inequality projection for early fluid tests. The full
    contact module will later replace it with XPBD contact constraints.
    """

    def __init__(self, state: SimulationState):
        self.state = state

    @ti.kernel
    def project(
        self,
        min_x: ti.f32,
        min_y: ti.f32,
        min_z: ti.f32,
        max_x: ti.f32,
        max_y: ti.f32,
        max_z: ti.f32,
        radius: ti.f32,
    ):
        n = self.state.particle_count[None]
        lower = ti.Vector([min_x + radius, min_y + radius, min_z + radius])
        upper = ti.Vector([max_x - radius, max_y - radius, max_z - radius])

        for i in range(self.state.max_particles):
            if i < n and self.state.inv_mass[i] > 0.0:
                p = self.state.x[i]
                p[0] = ti.min(ti.max(p[0], lower[0]), upper[0])
                p[1] = ti.min(ti.max(p[1], lower[1]), upper[1])
                p[2] = ti.min(ti.max(p[2], lower[2]), upper[2])
                self.state.x[i] = p

