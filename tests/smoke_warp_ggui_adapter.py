"""Render a Warp array through the existing Taichi GGUI visual layer."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


def main() -> None:
    os.environ["XPBD_BACKEND"] = "warp"
    from xpbd.core.runtime import init_taichi_cuda

    init_taichi_cuda()
    import warp as wp
    from xpbd.render.ggui_particles import (
        GGUIParticleRenderer,
        ParticleRenderConfig,
    )
    from warp_xpbd.core.state import SimulationState

    state = SimulationState(3, wp.get_device("cuda:0"))
    state.upload_particles(
        np.array([[0, 0, 0], [0.2, 0, 0], [0, 0.2, 0]], np.float32),
        np.ones(3, np.float32),
    )
    with tempfile.TemporaryDirectory(prefix="warp_ggui_") as directory:
        output = Path(directory) / "frame.png"
        renderer = GGUIParticleRenderer(
            ParticleRenderConfig(resolution=(320, 240)), show_window=False
        )
        try:
            renderer.render_particles(state.x, 3, save_image=output)
        finally:
            renderer.destroy()
        assert output.stat().st_size > 1024
    print("smoke_warp_ggui_adapter passed")


if __name__ == "__main__":
    main()
