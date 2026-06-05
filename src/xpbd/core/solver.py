"""XPBD solver loop."""

import taichi as ti

from xpbd.core.config import SolverConfig
from xpbd.core.integrator import ParticleIntegrator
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
        self.integrator = ParticleIntegrator(state)

    def step(self) -> None:
        sub_dt = self.config.dt / self.config.substeps
        for _ in range(self.config.substeps):
            self.integrator.predict_positions(sub_dt, self.config.gravity_y)
            self.distance_constraints.reset_lambdas()
            for _ in range(self.config.iterations):
                self.distance_constraints.solve(sub_dt)
            self.integrator.update_velocities(sub_dt)
