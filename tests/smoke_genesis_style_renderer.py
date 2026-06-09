"""Smoke test for the Genesis-style transparent particle renderer."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from xpbd.render.ggui_particles import ParticleRenderConfig
from xpbd.render.genesis_style_particles import (
    GenesisStyleParticleRenderer,
    RenderMaterial,
    RenderSurface,
)


def main() -> None:
    material = RenderMaterial.from_surface(RenderSurface((0.5, 0.6, 0.7), 0.5))
    assert material.alpha_mode == "BLEND"
    assert material.is_transparent
    assert material.base_color_factor == (0.5, 0.6, 0.7, 0.5)

    renderer = GenesisStyleParticleRenderer(
        ParticleRenderConfig(title="genesis-style-renderer-smoke", resolution=(160, 120)),
        show_window=False,
    )
    try:
        renderer.begin_frame()
        renderer.draw_particle_field(
            [[0.0, 0.0, 0.0]],
            1,
            radius=0.01,
            color=(1.0, 0.0, 0.0),
            opacity=0.4,
        )
        vertices = [
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [0.0, 0.1, 0.0],
            [0.0, 0.0, 0.1],
        ]
        faces = [
            [0, 1, 2],
            [0, 1, 3],
            [0, 2, 3],
            [1, 2, 3],
        ]
        renderer.draw_triangle_mesh(vertices, faces, color=(0.7, 0.7, 0.7), opacity=0.5)
        renderer.draw_wireframe_mesh(vertices, faces, color=(1.0, 1.0, 1.0), opacity=0.8)
        renderer.end_frame()
        renderer.show()
    finally:
        renderer.destroy()

    print("smoke_genesis_style_renderer ok")


if __name__ == "__main__":
    main()
