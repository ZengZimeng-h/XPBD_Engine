"""Taichi/Warp parity for simultaneous three-plane box contact."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from xpbd.collision.primitive import BoxContactGenerator as TaichiGenerator
from xpbd.constraints.contact import ContactConstraints as TaichiContacts
from xpbd.core.runtime import init_taichi_cuda
from xpbd.core.state import SimulationState as TaichiState


def taichi_result() -> np.ndarray:
    state = TaichiState(1)
    position = np.array([[-1.2, -0.2, -1.2]], np.float32)
    state.particle_count[None] = 1
    state.x.from_numpy(position)
    state.x_prev.from_numpy(position)
    state.v.from_numpy(np.zeros_like(position))
    state.inv_mass.from_numpy(np.ones(1, np.float32))
    contacts = TaichiContacts(6, state)
    contacts.clear()
    TaichiGenerator(state, contacts).generate(
        -1.0, 0.0, -1.0, 1.0, 1.0, 1.0, 0.05, 0.0, 0.0
    )
    for _ in range(40):
        contacts.solve(1.0 / 120.0)
    return state.x.to_numpy()


def warp_result() -> np.ndarray:
    from warp_xpbd.collision.primitive import BoxContactGenerator
    from warp_xpbd.constraints.contact import ContactConstraints
    from warp_xpbd.core.runtime import init_warp_cuda
    from warp_xpbd.core.state import SimulationState

    device = init_warp_cuda()
    state = SimulationState(1, device)
    state.upload_particles(
        np.array([[-1.2, -0.2, -1.2]], np.float32),
        np.ones(1, np.float32),
    )
    contacts = ContactConstraints(6, state)
    contacts.clear()
    BoxContactGenerator(state, contacts).generate(
        -1.0, 0.0, -1.0, 1.0, 1.0, 1.0, 0.05, 0.0, 0.0
    )
    for _ in range(40):
        contacts.solve(1.0 / 120.0)
    return state.positions_numpy()


def main() -> None:
    init_taichi_cuda()
    taichi = taichi_result()
    warp = warp_result()
    error = float(np.max(np.abs(taichi - warp)))
    assert error < 1.0e-6
    print("smoke_contact_backend_parity passed")
    print(f"max_error {error:.6e}")


if __name__ == "__main__":
    main()
