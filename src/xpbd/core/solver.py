"""XPBD solver loop."""

import taichi as ti

from xpbd.core.config import SolverConfig
from xpbd.core.state import SimulationState
from xpbd.constraints.distance import DistanceConstraints


@ti.data_oriented
class XPBDSolver:
    """Minimal solver that advances particles with XPBD constraints."""

    def __init__(
        self,
        state: SimulationState,
        distance_constraints: DistanceConstraints,
        config: SolverConfig,
    ):
        self.state = state
        self.distance_constraints = distance_constraints
        self.config = config

    @ti.kernel
    def _predict_positions(self, dt: ti.f32, gravity_y: ti.f32):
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
    def _update_velocities(self, dt: ti.f32):
        n = self.state.particle_count[None]
        zero = ti.Vector([0.0, 0.0, 0.0])

        for i in range(self.state.max_particles):
            if i < n:
                if self.state.inv_mass[i] > 0.0:
                    self.state.v[i] = (self.state.x[i] - self.state.x_prev[i]) / dt
                else:
                    self.state.v[i] = zero

    def step(self) -> None:
        sub_dt = self.config.dt / self.config.substeps
        for _ in range(self.config.substeps):
            self._predict_positions(sub_dt, self.config.gravity_y)
            self.distance_constraints.reset_lambdas()
            for _ in range(self.config.iterations):
                self.distance_constraints.solve(sub_dt)
            self._update_velocities(sub_dt)

