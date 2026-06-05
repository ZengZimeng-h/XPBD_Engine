"""GPU particle rendering through Taichi GGUI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import taichi as ti


@dataclass(frozen=True)
class ParticleRenderConfig:
    title: str = "XPBD Particles"
    resolution: tuple[int, int] = (1280, 720)
    camera_position: tuple[float, float, float] = (1.8, 1.3, 1.8)
    camera_lookat: tuple[float, float, float] = (0.45, 0.35, 0.45)
    camera_up: tuple[float, float, float] = (0.0, 1.0, 0.0)
    particle_radius: float = 0.025
    particle_color: tuple[float, float, float] = (0.2, 0.55, 1.0)
    ambient_light: tuple[float, float, float] = (0.25, 0.25, 0.25)
    point_light_position: tuple[float, float, float] = (2.0, 3.0, 2.0)
    point_light_color: tuple[float, float, float] = (1.0, 1.0, 1.0)


class GGUIParticleRenderer:
    """Render Taichi Vector fields as particles using GPU GGUI.

    The centers argument passed to render_particles is kept as a Taichi field,
    so particle positions already living on the GPU can be rendered directly
    through Taichi's GGUI scene without CPU-side plotting.
    """

    def __init__(self, config: ParticleRenderConfig, show_window: bool = True):
        self.config = config
        self.window = ti.ui.Window(
            config.title,
            res=config.resolution,
            vsync=False,
            show_window=show_window,
        )
        self.canvas = self.window.get_canvas()
        self.scene = self.window.get_scene()
        self.camera = ti.ui.Camera()
        self.camera.position(*config.camera_position)
        self.camera.lookat(*config.camera_lookat)
        self.camera.up(*config.camera_up)

    def render_particles(
        self,
        centers,
        particle_count: int,
        save_image: str | Path | None = None,
    ) -> None:
        self.scene.set_camera(self.camera)
        self.scene.ambient_light(self.config.ambient_light)
        self.scene.point_light(
            pos=self.config.point_light_position,
            color=self.config.point_light_color,
        )
        self.scene.particles(
            centers,
            radius=self.config.particle_radius,
            color=self.config.particle_color,
            index_count=particle_count,
        )
        self.canvas.scene(self.scene)

        if save_image is not None:
            save_path = Path(save_image)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            self.window.save_image(str(save_path))
        else:
            self.window.show()

    def destroy(self) -> None:
        self.window.destroy()
