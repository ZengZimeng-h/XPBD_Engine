"""GPU particle rendering through Taichi GGUI."""

import math
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import taichi as ti

from xpbd.core.state import SimulationState


@dataclass(frozen=True)
class ParticleRenderConfig:
    title: str = "XPBD Particles"
    resolution: tuple[int, int] = (1280, 720)
    camera_position: tuple[float, float, float] = (1.8, 1.3, 1.8)
    camera_lookat: tuple[float, float, float] = (0.45, 0.35, 0.45)
    camera_up: tuple[float, float, float] = (0.0, 1.0, 0.0)
    particle_radius: float = 0.025
    particle_color: tuple[float, float, float] = (0.2, 0.55, 1.0)
    particle_opacity: float = 1.0
    ambient_light: tuple[float, float, float] = (0.25, 0.25, 0.25)
    point_light_position: tuple[float, float, float] = (2.0, 3.0, 2.0)
    point_light_color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    orbit_rotate_speed: float = 5.0
    orbit_pan_speed: float = 1.2
    orbit_zoom_speed: float = 0.12
    orbit_min_distance: float = 0.05
    orbit_max_distance: float = 50.0


class GGUIParticleRenderer:
    """Render Taichi Vector fields as particles using GPU GGUI.

    The centers argument passed to render_particles is kept as a Taichi field,
    so particle positions already living on the GPU can be rendered directly
    through Taichi's GGUI scene without CPU-side plotting.
    """

    def __init__(self, config: ParticleRenderConfig, show_window: bool = True):
        self.config = config
        record_dir = os.environ.get("XPBD_RECORD_FRAMES")
        self._record_dir = Path(record_dir).resolve() if record_dir else None
        self._record_frame = 0
        self._record_every = max(1, int(os.environ.get("XPBD_RECORD_EVERY", "1")))
        offscreen_recording = (
            self._record_dir is not None
            and os.environ.get("XPBD_RECORD_OFFSCREEN", "1") != "0"
        )
        self._show_window = show_window and not offscreen_recording
        if self._record_dir is not None:
            self._record_dir.mkdir(parents=True, exist_ok=True)
        self.window = ti.ui.Window(
            config.title,
            res=config.resolution,
            vsync=False,
            show_window=self._show_window,
        )
        self.canvas = self.window.get_canvas()
        self.scene = self.window.get_scene()
        self.camera = ti.ui.Camera()
        self._target = [float(v) for v in config.camera_lookat]
        self._world_up = _normalize(config.camera_up)
        self._distance, self._yaw, self._pitch = _camera_orbit_from_config(config)
        self._last_cursor_pos: tuple[float, float] | None = None
        self._exit_requested = False
        self._restart_requested = False
        self._warp_position_fields: dict[int, object] = {}
        self._apply_camera_state()

    def render_particles(
        self,
        centers,
        particle_count: int,
        save_image: str | Path | None = None,
    ) -> None:
        self.draw_particles(centers, particle_count)

        if save_image is not None:
            self.save_image(save_image)
        else:
            self.show()

    def draw_particles(self, centers, particle_count: int) -> None:
        self.begin_frame()
        self.draw_particle_field(centers, particle_count)
        self.end_frame()

    def begin_frame(self) -> None:
        self.poll_input()
        self.scene.set_camera(self.camera)
        self.scene.ambient_light(self.config.ambient_light)
        self.scene.point_light(
            pos=self.config.point_light_position,
            color=self.config.point_light_color,
        )

    def draw_particle_field(
        self,
        centers,
        particle_count: int,
        radius: float | None = None,
        color: tuple[float, float, float] | None = None,
        opacity: float | None = None,
    ) -> None:
        if type(centers).__module__.startswith("warp."):
            # Rendering-only interoperability path. Warp owns simulation
            # state; Taichi GGUI receives a synchronized snapshot.
            key = id(centers)
            buffer = self._warp_position_fields.get(key)
            if buffer is None or buffer.shape[0] != centers.shape[0]:
                buffer = ti.Vector.field(3, dtype=ti.f32, shape=centers.shape[0])
                self._warp_position_fields[key] = buffer
            buffer.from_numpy(centers.numpy())
            centers = buffer
        rgb = self.config.particle_color if color is None else color
        alpha = self.config.particle_opacity if opacity is None else opacity
        self.scene.particles(
            centers,
            radius=self.config.particle_radius if radius is None else radius,
            color=(
                rgb[0],
                rgb[1],
                rgb[2],
                max(0.0, min(1.0, alpha)),
            ),
            index_count=particle_count,
        )

    def end_frame(self) -> None:
        self.canvas.scene(self.scene)

    def save_image(self, save_image: str | Path) -> None:
        save_path = Path(save_image)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        self.window.save_image(str(save_path))

    def show(self) -> None:
        if (
            self._record_dir is not None
            and self._record_frame % self._record_every == 0
        ):
            output_index = self._record_frame // self._record_every
            self.save_image(self._record_dir / f"frame_{output_index:05d}.png")
        self._record_frame += 1
        if self._show_window:
            self.window.show()

    def is_open(self) -> bool:
        return self.window.running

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
        """Run a windowed simulation with default interactive controls.

        All GGUI simulations using this loop get the same controls: LMB orbit,
        MMB pan, mouse-wheel zoom, R restart through the optional reset
        callback, and Esc exit.
        """

        start_wall_time = time.perf_counter()
        completed_steps = 0
        draw()

        while self.is_open():
            self.poll_input()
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
                    draw()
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

    def poll_input(self) -> None:
        if not self._show_window:
            return

        for event in self.window.get_events():
            key = getattr(event, "key", None)
            if key == _WHEEL_KEY:
                self._apply_wheel_zoom(getattr(event, "delta", (0.0, 0.0)))
            elif not _is_press_event(event):
                continue
            elif key == ti.ui.ESCAPE:
                self._exit_requested = True
            elif key == "r" or key == "R":
                self._restart_requested = True

        self._update_mouse_camera()

    def exit_requested(self) -> bool:
        return self._exit_requested

    def restart_requested(self) -> bool:
        return self._restart_requested

    def consume_restart_requested(self) -> bool:
        requested = self._restart_requested
        self._restart_requested = False
        return requested

    def destroy(self) -> None:
        self.window.destroy()

    def _update_mouse_camera(self) -> None:
        cursor = self.window.get_cursor_pos()
        cursor_pos = (float(cursor[0]), float(cursor[1]))
        if self._last_cursor_pos is None:
            self._last_cursor_pos = cursor_pos
            return

        dx = cursor_pos[0] - self._last_cursor_pos[0]
        dy = cursor_pos[1] - self._last_cursor_pos[1]
        self._last_cursor_pos = cursor_pos

        if self.window.is_pressed(ti.ui.LMB):
            self._yaw -= dx * self.config.orbit_rotate_speed
            self._pitch += dy * self.config.orbit_rotate_speed
            max_pitch = math.radians(89.0)
            self._pitch = max(-max_pitch, min(max_pitch, self._pitch))
            self._apply_camera_state()
        elif self.window.is_pressed(ti.ui.MMB):
            position = self._camera_position()
            forward = _normalize(_sub(self._target, position))
            right = _normalize(_cross(forward, self._world_up))
            up = _normalize(_cross(right, forward))
            pan_scale = self._distance * self.config.orbit_pan_speed
            pan = _add(
                _mul(right, -dx * pan_scale),
                _mul(up, dy * pan_scale),
            )
            self._target = list(_add(self._target, pan))
            self._apply_camera_state()

    def _apply_wheel_zoom(self, delta) -> None:
        wheel_y = _event_delta_y(delta)
        zoom_speed = max(0.0, self.config.orbit_zoom_speed)
        if abs(wheel_y) < 1.0e-8 or zoom_speed == 0.0:
            return

        min_distance = max(1.0e-6, self.config.orbit_min_distance)
        max_distance = max(min_distance, self.config.orbit_max_distance)
        scale = math.exp(-wheel_y * zoom_speed)
        self._distance = max(
            min_distance,
            min(max_distance, self._distance * scale),
        )
        self._apply_camera_state()

    def _camera_position(self) -> tuple[float, float, float]:
        horizontal = self._distance * math.cos(self._pitch)
        return (
            self._target[0] + horizontal * math.sin(self._yaw),
            self._target[1] + self._distance * math.sin(self._pitch),
            self._target[2] + horizontal * math.cos(self._yaw),
        )

    def _apply_camera_state(self) -> None:
        position = self._camera_position()
        self.camera.position(*position)
        self.camera.lookat(*self._target)
        self.camera.up(*self._world_up)


_WHEEL_KEY = "Wheel"


def _is_press_event(event) -> bool:
    event_type = getattr(event, "type", None)
    if event_type is None:
        return True
    return str(event_type).lower().endswith("press")


def _event_delta_y(delta) -> float:
    if delta is None:
        return 0.0
    try:
        return float(delta[1])
    except (IndexError, TypeError, ValueError):
        try:
            return float(delta)
        except (TypeError, ValueError):
            return 0.0


def _camera_orbit_from_config(
    config: ParticleRenderConfig,
) -> tuple[float, float, float]:
    offset = _sub(config.camera_position, config.camera_lookat)
    distance = max(_length(offset), 1.0e-6)
    yaw = math.atan2(offset[0], offset[2])
    pitch = math.asin(max(-1.0, min(1.0, offset[1] / distance)))
    return distance, yaw, pitch


def _add(
    a: tuple[float, float, float] | list[float],
    b: tuple[float, float, float] | list[float],
) -> tuple[float, float, float]:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _sub(
    a: tuple[float, float, float] | list[float],
    b: tuple[float, float, float] | list[float],
) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _mul(
    a: tuple[float, float, float],
    scalar: float,
) -> tuple[float, float, float]:
    return (a[0] * scalar, a[1] * scalar, a[2] * scalar)


def _cross(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _length(a: tuple[float, float, float]) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _normalize(
    a: tuple[float, float, float],
) -> tuple[float, float, float]:
    length = _length(a)
    if length < 1.0e-8:
        return (0.0, 1.0, 0.0)
    return (a[0] / length, a[1] / length, a[2] / length)


@ti.data_oriented
class ParticleRangeRenderBuffer:
    """GPU buffer used to render a contiguous slice of SimulationState.x."""

    def __init__(self, max_particles: int, state: SimulationState):
        self.max_particles = int(max_particles)
        self.state = state
        self.centers = ti.Vector.field(3, dtype=ti.f32, shape=self.max_particles)
        self._warp_state = type(state.x).__module__.startswith("warp.")

    def copy_from(self, start: int, count: int):
        if self._warp_state:
            values = self.state.x.numpy()
            upload = np.zeros((self.max_particles, 3), dtype=np.float32)
            upload[:count] = values[start : start + count]
            self.centers.from_numpy(upload)
        else:
            self._copy_from_taichi(start, count)

    @ti.kernel
    def _copy_from_taichi(self, start: ti.i32, count: ti.i32):
        zero = ti.Vector([0.0, 0.0, 0.0])
        for i in range(self.max_particles):
            if i < count:
                self.centers[i] = self.state.x[start + i]
            else:
                self.centers[i] = zero
