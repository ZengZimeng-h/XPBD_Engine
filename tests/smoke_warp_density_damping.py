"""Verify that high fluid viscosity affects the Warp density-constraint solve."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import warp as wp


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from warp_xpbd.scene.fluid_box import FluidBoxConfig, WarpFluidBoxSimulation


def run_fluid(damping_beta: float) -> np.ndarray:
    config = FluidBoxConfig(
        shape=(4, 4, 4),
        spacing=0.075,
        origin=(0.32, 0.45, 0.32),
        particle_mass=1.0,
        particle_radius=0.035,
        kernel_radius=0.15,
        gravity_y=0.0,
        density_compliance=1.0e-4,
        density_damping_beta=damping_beta,
        box_min=(0.0, 0.0, 0.0),
        box_max=(1.0, 1.0, 1.0),
    )
    simulation = WarpFluidBoxSimulation(config)
    positions = simulation.positions_numpy()
    center = positions.mean(axis=0)
    velocities = np.zeros((simulation.state.max_particles, 3), dtype=np.float32)
    # The UPP density constraint is unilateral: expansion (under-density)
    # intentionally produces no correction. Compress the block so the test
    # activates the XPBD density constraint and its Rayleigh damping term.
    velocities[: simulation.fluid_count] = (center - positions) * 4.0
    simulation.state.v = wp.array(
        velocities,
        dtype=wp.vec3,
        device=simulation.device,
    )

    for _ in range(8):
        simulation.step()

    result = simulation.positions_numpy()
    if not np.all(np.isfinite(result)):
        raise AssertionError("high viscosity produced non-finite particle positions")
    return result


def main() -> None:
    undamped = run_fluid(0.0)
    high_viscosity = run_fluid(5000.0)
    trajectory_delta = float(np.linalg.norm(high_viscosity - undamped))

    if not math.isfinite(trajectory_delta):
        raise AssertionError("viscosity trajectory delta is not finite")
    if trajectory_delta <= 1.0e-7:
        raise AssertionError("fluid viscosity did not affect the Warp trajectory")

    print("smoke_warp_density_damping passed")
    print("fluid_viscosity 5.000000e+03")
    print(f"trajectory_delta {trajectory_delta:.6e}")


if __name__ == "__main__":
    main()
