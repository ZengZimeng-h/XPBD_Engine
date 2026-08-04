"""Accuracy checks for Warp analytic halfspace contacts."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from warp_xpbd.collision.primitive import BoxContactGenerator
from warp_xpbd.constraints.contact import ContactConstraints
from warp_xpbd.core.runtime import init_warp_cuda
from warp_xpbd.core.state import SimulationState


def solve_position(position: tuple[float, float, float], iterations: int) -> np.ndarray:
    device = init_warp_cuda()
    state = SimulationState(1, device)
    state.upload_particles(
        np.asarray([position], dtype=np.float32),
        np.ones(1, dtype=np.float32),
    )
    contacts = ContactConstraints(6, state)
    generator = BoxContactGenerator(state, contacts)
    contacts.clear()
    generator.generate(-1.0, 0.0, -1.0, 1.0, 1.0, 1.0, 0.05, 0.0, 0.0)
    for _ in range(iterations):
        contacts.solve(1.0 / 120.0)
    assert contacts.overflows() == 0
    return state.positions_numpy()[0]


def main() -> None:
    # A single active plane must project exactly in one iteration.
    floor = solve_position((0.0, -0.2, 0.0), 1)
    assert abs(float(floor[1]) - 0.05) < 1.0e-6

    # Three simultaneous planes use UPP Jacobi averaging and converge without
    # racing writes or omitting two of the corner constraints.
    corner = solve_position((-1.2, -0.2, -1.2), 40)
    expected = np.array([-0.95, 0.05, -0.95], dtype=np.float32)
    assert np.max(np.abs(corner - expected)) < 1.0e-5
    print("smoke_warp_contact_accuracy passed")


if __name__ == "__main__":
    main()
