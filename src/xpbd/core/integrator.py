"""Particle integration kernels shared by examples and solvers."""

import taichi as ti

from xpbd.core.state import SimulationState


@ti.data_oriented
class ParticleIntegrator:
    """Semi-implicit position prediction and velocity update."""

    def __init__(self, state: SimulationState):
        self.state = state

    @ti.kernel
    def predict_positions(self, dt: ti.f32, gravity_y: ti.f32):
        n = self.state.particle_count[None]
        gravity = ti.Vector([0.0, gravity_y, 0.0])
        zero = ti.Vector([0.0, 0.0, 0.0])

        for i in range(self.state.max_particles):
            if i < n:
                self.state.x_prev[i] = self.state.x[i]
                if self.state.inv_mass[i] > 0.0:
                    self.state.v[i] += gravity * dt
                    self.state.x[i] += self.state.v[i] * dt
                else:
                    self.state.v[i] = zero

    @ti.kernel
    def update_velocities(self, dt: ti.f32):
        n = self.state.particle_count[None]
        zero = ti.Vector([0.0, 0.0, 0.0])

        for i in range(self.state.max_particles):
            if i < n:
                if self.state.inv_mass[i] > 0.0:
                    self.state.v[i] = (self.state.x[i] - self.state.x_prev[i]) / dt
                else:
                    self.state.v[i] = zero

