"""Smoke test for default GGUI camera controls."""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from xpbd.core.runtime import init_taichi_cuda
from xpbd.render.ggui_particles import GGUIParticleRenderer, ParticleRenderConfig


def main() -> None:
    init_taichi_cuda()

    renderer = GGUIParticleRenderer(
        ParticleRenderConfig(
            title="Camera Control Smoke",
            resolution=(320, 240),
            camera_position=(0.0, 0.0, 1.0),
            camera_lookat=(0.0, 0.0, 0.0),
            orbit_zoom_speed=10.0,
            orbit_min_distance=0.5,
            orbit_max_distance=2.0,
        ),
        show_window=False,
    )

    try:
        if abs(renderer._distance - 1.0) > 1.0e-6:
            raise AssertionError("unexpected initial camera distance")

        renderer._apply_wheel_zoom((0.0, 1.0))
        if abs(renderer._distance - 0.5) > 1.0e-6:
            raise AssertionError("wheel-up zoom did not clamp to min distance")

        renderer._apply_wheel_zoom((0.0, -1.0))
        if abs(renderer._distance - 2.0) > 1.0e-6:
            raise AssertionError("wheel-down zoom did not clamp to max distance")
    finally:
        renderer.destroy()

    print("smoke_renderer_camera_controls passed")


if __name__ == "__main__":
    main()
