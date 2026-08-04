"""Configuration containers for the Warp XPBD solver."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SolverConfig:
    dt: float = 1.0 / 120.0
    substeps: int = 1
    iterations: int = 16
    gravity_y: float = -9.81

    def __post_init__(self) -> None:
        if self.dt <= 0.0:
            raise ValueError("dt must be positive")
        if self.substeps < 1:
            raise ValueError("substeps must be at least 1")
        if self.iterations < 1:
            raise ValueError("iterations must be at least 1")
