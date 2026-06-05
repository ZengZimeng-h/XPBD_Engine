"""Small configuration containers for XPBD simulations."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SolverConfig:
    dt: float = 1.0 / 120.0
    substeps: int = 1
    iterations: int = 16
    gravity_y: float = -9.81

