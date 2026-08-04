"""Genesis-style RGBA particle and mesh rendering with OpenGL blending.

This module intentionally mirrors the rendering data flow used by Genesis:
surface shortcuts are resolved into RGBA material data, materials decide
whether they need alpha blending, and transparent layers are rendered with
the OpenGL blend function used by Genesis' pyrender backend:

    src_alpha, one_minus_src_alpha

The simulation state and solver stay in Taichi. This renderer only owns the
visual material and windowing path. Mesh rendering follows Genesis'
``surface.vis_mode`` split in a lightweight way: particles remain the solver
representation, while visual triangle meshes or wireframes can be drawn as a
separate view layer.
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from xpbd.render.ggui_particles import ParticleRenderConfig


@dataclass(frozen=True)
class ColorTexture:
    """Single-color texture matching Genesis' color/opacity shortcut model."""

    color: tuple[float, ...]

    def check_dim(self, dim: int) -> "ColorTexture | None":
        if len(self.color) > dim:
            return ColorTexture((self.color[dim],))
        return None


@dataclass(frozen=True)
class RenderSurface:
    """Visual surface shortcut: color plus scalar opacity."""

    color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    opacity: float = 1.0

    def rgba_texture(self) -> ColorTexture:
        color = _clamp_color(self.color)
        opacity = _clamp01(self.opacity)
        return ColorTexture((color[0], color[1], color[2], opacity))


@dataclass(frozen=True)
class RenderMaterial:
    """Minimal material state needed for Genesis-style transparency."""

    base_color_factor: tuple[float, float, float, float]
    alpha_mode: str

    @classmethod
    def from_surface(cls, surface: RenderSurface) -> "RenderMaterial":
        rgba = _rgba_from_texture(surface.rgba_texture())
        alpha_mode = "BLEND" if rgba[3] < 1.0 else "OPAQUE"
        return cls(base_color_factor=rgba, alpha_mode=alpha_mode)

    @property
    def is_transparent(self) -> bool:
        return self.alpha_mode == "BLEND" and self.base_color_factor[3] < 1.0


class GenesisStyleParticleRenderer:
    """Render particle layers through an RGBA/OpenGL material pipeline."""

    def __init__(self, config: ParticleRenderConfig, show_window: bool = True):
        self.config = config
        record_dir = os.environ.get("XPBD_RECORD_FRAMES")
        self._record_dir = Path(record_dir).resolve() if record_dir else None
        self._record_frame = 0
        self._record_every = max(1, int(os.environ.get("XPBD_RECORD_EVERY", "1")))
        self._record_pending = False
        offscreen_recording = (
            self._record_dir is not None
            and os.environ.get("XPBD_RECORD_OFFSCREEN", "1") != "0"
        )
        self._show_window = show_window and not offscreen_recording
        if self._record_dir is not None:
            self._record_dir.mkdir(parents=True, exist_ok=True)
        self._closed = False
        self._restart_requested = False
        self._exit_requested = False
        self._particle_layer_count = 0
        self._mesh_layer_count = 0
        self._line_layer_count = 0
        self._particle_layers: list[Any] = []
        self._mesh_layers: list[Any] = []
        self._line_layers: list[Any] = []

        self._app, self._scene = _import_vispy()
        self.canvas = self._scene.SceneCanvas(
            keys=None,
            show=self._show_window,
            size=config.resolution,
            title=config.title,
            bgcolor=(0.035, 0.04, 0.045, 1.0),
        )
        self.view = self.canvas.central_widget.add_view()
        self.view.camera = self._make_camera(config)
        self.canvas.events.key_press.connect(self._on_key_press)
        self.canvas.events.close.connect(self._on_close)

    def begin_frame(self) -> None:
        self._particle_layer_count = 0
        self._mesh_layer_count = 0
        self._line_layer_count = 0

    def draw_particle_field(
        self,
        centers,
        particle_count: int,
        radius: float | None = None,
        color: tuple[float, ...] | None = None,
        opacity: float | None = None,
    ) -> None:
        positions = _positions_to_numpy(centers, particle_count)
        layer = self._next_particle_layer()

        rgb, alpha = _split_color_and_opacity(
            self.config.particle_color if color is None else color,
            self.config.particle_opacity if opacity is None else opacity,
        )
        material = RenderMaterial.from_surface(RenderSurface(rgb, alpha))
        point_size = self._point_size(radius)

        layer.visible = particle_count > 0
        layer.set_data(
            positions,
            size=point_size,
            face_color=material.base_color_factor,
            edge_color=material.base_color_factor,
            edge_width=0.0,
            symbol="disc",
        )
        # Same transparency state as Genesis' pyrender path:
        # glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA).
        if material.is_transparent:
            layer.set_gl_state(
                depth_test=True,
                blend=True,
                blend_func=("src_alpha", "one_minus_src_alpha"),
            )
        else:
            layer.set_gl_state(depth_test=True, blend=False)

    def draw_triangle_mesh(
        self,
        vertices,
        faces,
        *,
        color: tuple[float, ...] = (0.7, 0.72, 0.76),
        opacity: float = 1.0,
        wireframe: bool = False,
        line_width: float = 1.0,
    ) -> None:
        """Draw a triangle mesh surface or its wireframe.

        This is a visual-only path like Genesis' mesh ``vis_mode``: it does not
        change particle positions, constraints, or collision geometry.
        """

        vertices_np, faces_np = _mesh_to_numpy(vertices, faces)
        if wireframe:
            self.draw_wireframe_mesh(
                vertices_np,
                faces_np,
                color=color,
                opacity=opacity,
                line_width=line_width,
            )
            return

        layer = self._next_mesh_layer()
        rgb, alpha = _split_color_and_opacity(color, opacity)
        material = RenderMaterial.from_surface(RenderSurface(rgb, alpha))

        layer.visible = len(vertices_np) > 0 and len(faces_np) > 0
        layer.set_data(
            vertices=vertices_np,
            faces=faces_np,
            color=material.base_color_factor,
        )
        _set_visual_gl_state(layer, material)

    def draw_wireframe_mesh(
        self,
        vertices,
        faces,
        *,
        color: tuple[float, ...] = (0.7, 0.72, 0.76),
        opacity: float = 1.0,
        line_width: float = 1.0,
    ) -> None:
        """Draw triangle mesh edges as line segments."""

        vertices_np, faces_np = _mesh_to_numpy(vertices, faces)
        edge_positions = _mesh_edge_positions(vertices_np, faces_np)
        layer = self._next_line_layer()
        rgb, alpha = _split_color_and_opacity(color, opacity)
        material = RenderMaterial.from_surface(RenderSurface(rgb, alpha))

        layer.visible = len(edge_positions) > 0
        layer.set_data(
            pos=edge_positions,
            connect="segments",
            color=material.base_color_factor,
            width=max(1.0, float(line_width)),
        )
        _set_visual_gl_state(layer, material)

    def end_frame(self) -> None:
        _hide_unused_layers(self._particle_layers, self._particle_layer_count)
        _hide_unused_layers(self._mesh_layers, self._mesh_layer_count)
        _hide_unused_layers(self._line_layers, self._line_layer_count)
        self.canvas.update()
        self._record_pending = True

    def show(self) -> None:
        self._app.process_events()
        if self._record_dir is not None and self._record_pending:
            if self._record_frame % self._record_every == 0:
                output_index = self._record_frame // self._record_every
                rgba = self.canvas.render(alpha=True)
                Image.fromarray(rgba).save(
                    self._record_dir / f"frame_{output_index:05d}.png"
                )
            self._record_frame += 1
            self._record_pending = False

    def is_open(self) -> bool:
        return not self._closed

    def exit_requested(self) -> bool:
        return self._exit_requested

    def restart_requested(self) -> bool:
        return self._restart_requested

    def consume_restart_requested(self) -> bool:
        requested = self._restart_requested
        self._restart_requested = False
        return requested

    def destroy(self) -> None:
        if not self._closed:
            self.canvas.close()
            self._app.process_events()
        self._closed = True

    def run_window_loop(
        self,
        *,
        steps: int,
        dt: float,
        step: Callable[[], None],
        draw: Callable[[], None],
        reset: Callable[[], None] | None = None,
        realtime: bool = False,
        keep_open: bool = False,
    ) -> int:
        start_wall_time = time.perf_counter()
        completed_steps = 0
        draw()
        self.show()

        while self.is_open():
            self.show()
            if self.exit_requested():
                break
            if self.consume_restart_requested():
                if reset is not None:
                    reset()
                    start_wall_time = time.perf_counter()
                    completed_steps = 0
                    draw()
                continue

            if completed_steps >= steps:
                if keep_open:
                    time.sleep(0.01)
                    continue
                break

            step()
            completed_steps += 1
            draw()

            if realtime:
                target_time = start_wall_time + completed_steps * dt
                sleep_time = target_time - time.perf_counter()
                if sleep_time > 0.0:
                    time.sleep(sleep_time)

        return completed_steps

    def _next_particle_layer(self):
        if self._particle_layer_count == len(self._particle_layers):
            layer = self._scene.visuals.Markers(parent=self.view.scene)
            self._particle_layers.append(layer)
        layer = self._particle_layers[self._particle_layer_count]
        self._particle_layer_count += 1
        return layer

    def _next_mesh_layer(self):
        if self._mesh_layer_count == len(self._mesh_layers):
            layer = self._scene.visuals.Mesh(parent=self.view.scene, shading=None)
            self._mesh_layers.append(layer)
        layer = self._mesh_layers[self._mesh_layer_count]
        self._mesh_layer_count += 1
        return layer

    def _next_line_layer(self):
        if self._line_layer_count == len(self._line_layers):
            layer = self._scene.visuals.Line(parent=self.view.scene, method="gl")
            self._line_layers.append(layer)
        layer = self._line_layers[self._line_layer_count]
        self._line_layer_count += 1
        return layer

    def _point_size(self, radius: float | None) -> float:
        world_radius = self.config.particle_radius if radius is None else radius
        distance = max(1.0e-6, _camera_distance(self.config))
        fov = math.radians(45.0)
        screen_height = float(self.config.resolution[1])
        return max(1.0, 2.0 * world_radius * screen_height / (2.0 * math.tan(fov * 0.5) * distance))

    def _make_camera(self, config: ParticleRenderConfig):
        distance, yaw, pitch = _camera_orbit_from_config(config)
        camera = self._scene.cameras.TurntableCamera(
            fov=45.0,
            distance=distance,
            azimuth=math.degrees(yaw),
            elevation=math.degrees(pitch),
            center=config.camera_lookat,
            up="y",
        )
        return camera

    def _on_key_press(self, event) -> None:
        key = str(getattr(event, "key", ""))
        if key.lower() in ("r", "<key 'r'>"):
            self._restart_requested = True
        elif key.lower() in ("escape", "esc", "<key 'escape'>"):
            self._exit_requested = True
            self.destroy()

    def _on_close(self, _event) -> None:
        self._closed = True


def _import_vispy():
    try:
        from vispy import app, scene

        app.use_app("pyglet")
    except ImportError as exc:
        raise RuntimeError(
            "Genesis-style rendering requires vispy and pyglet. Install them in "
            "the taichi_xpbd environment with: python -m pip install vispy pyglet"
        ) from exc
    return app, scene


def _positions_to_numpy(centers, particle_count: int) -> np.ndarray:
    count = max(0, int(particle_count))
    if hasattr(centers, "to_numpy"):
        data = centers.to_numpy()
    else:
        data = np.asarray(centers)
    if data.ndim != 2 or data.shape[1] != 3:
        raise ValueError(f"particle positions must have shape (n, 3), got {data.shape}")
    return np.ascontiguousarray(data[:count], dtype=np.float32)


def _mesh_to_numpy(vertices, faces) -> tuple[np.ndarray, np.ndarray]:
    vertices_np = np.asarray(vertices, dtype=np.float32)
    faces_np = np.asarray(faces, dtype=np.int32)
    if vertices_np.ndim != 2 or vertices_np.shape[1] != 3:
        raise ValueError(f"mesh vertices must have shape (n, 3), got {vertices_np.shape}")
    if faces_np.ndim != 2 or faces_np.shape[1] != 3:
        raise ValueError(f"mesh faces must have shape (m, 3), got {faces_np.shape}")
    if len(faces_np) > 0:
        min_index = int(faces_np.min())
        max_index = int(faces_np.max())
        if min_index < 0 or max_index >= len(vertices_np):
            raise ValueError("mesh faces reference vertices outside the vertex array")
    return (
        np.ascontiguousarray(vertices_np, dtype=np.float32),
        np.ascontiguousarray(faces_np, dtype=np.int32),
    )


def _mesh_edge_positions(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    if len(vertices) == 0 or len(faces) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    edge_set: set[tuple[int, int]] = set()
    for a, b, c in faces:
        for i, j in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            if i > j:
                i, j = j, i
            edge_set.add((i, j))
    edges = np.asarray(sorted(edge_set), dtype=np.int32)
    segments = np.empty((len(edges) * 2, 3), dtype=np.float32)
    segments[0::2] = vertices[edges[:, 0]]
    segments[1::2] = vertices[edges[:, 1]]
    return np.ascontiguousarray(segments, dtype=np.float32)


def _set_visual_gl_state(layer, material: RenderMaterial) -> None:
    if material.is_transparent:
        layer.set_gl_state(
            depth_test=True,
            blend=True,
            blend_func=("src_alpha", "one_minus_src_alpha"),
        )
    else:
        layer.set_gl_state(depth_test=True, blend=False)


def _hide_unused_layers(layers: list[Any], used_count: int) -> None:
    for layer in layers[used_count:]:
        layer.visible = False


def _split_color_and_opacity(
    color: tuple[float, ...],
    opacity: float,
) -> tuple[tuple[float, float, float], float]:
    if len(color) < 3:
        raise ValueError("color must have at least three channels")
    rgb = _clamp_color((color[0], color[1], color[2]))
    alpha = _clamp01(opacity)
    if len(color) >= 4:
        alpha *= _clamp01(color[3])
    return rgb, alpha


def _rgba_from_texture(texture: ColorTexture) -> tuple[float, float, float, float]:
    color = texture.color
    if len(color) < 3:
        raise ValueError("RGBA texture source needs at least three color channels")
    alpha = color[3] if len(color) >= 4 else 1.0
    return (_clamp01(color[0]), _clamp01(color[1]), _clamp01(color[2]), _clamp01(alpha))


def _clamp_color(color: tuple[float, float, float]) -> tuple[float, float, float]:
    return (_clamp01(color[0]), _clamp01(color[1]), _clamp01(color[2]))


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _camera_distance(config: ParticleRenderConfig) -> float:
    dx = config.camera_position[0] - config.camera_lookat[0]
    dy = config.camera_position[1] - config.camera_lookat[1]
    dz = config.camera_position[2] - config.camera_lookat[2]
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _camera_orbit_from_config(
    config: ParticleRenderConfig,
) -> tuple[float, float, float]:
    dx = config.camera_position[0] - config.camera_lookat[0]
    dy = config.camera_position[1] - config.camera_lookat[1]
    dz = config.camera_position[2] - config.camera_lookat[2]
    distance = max(math.sqrt(dx * dx + dy * dy + dz * dz), 1.0e-6)
    yaw = math.atan2(dx, dz)
    pitch = math.asin(max(-1.0, min(1.0, dy / distance)))
    return distance, yaw, pitch
