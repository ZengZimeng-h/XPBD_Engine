"""Lightweight controllers for XPBD scene assembly."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import taichi as ti

from xpbd.core.state import SimulationState
from xpbd.geometry.transforms import rotation_matrix_xyz
from xpbd.scene.specs import AssetTransform, BoxColliderState, ParticleRange


class SceneController(Protocol):
    """Generic per-substep scene controller interface."""

    def update(self, time_seconds: float, dt: float) -> None:
        """Advance controlled state to the current substep."""


@dataclass
class LinearKinematicBoxController:
    """Move an axis-aligned collider by its transform's linear velocity."""

    collider: BoxColliderState

    def update(self, time_seconds: float, dt: float) -> None:
        self.collider.transform.advance(dt)


@ti.data_oriented
class KinematicAssetController:
    """Drive a sampled asset's particles by a rigid kinematic transform."""

    def __init__(
        self,
        *,
        state: SimulationState,
        particle_range: ParticleRange,
        local_positions: np.ndarray,
        transform: AssetTransform,
    ):
        self.state = state
        self.start = int(particle_range.start)
        self.count = int(particle_range.count)
        self.translation = [float(v) for v in transform.translation]
        self.rotation_euler = [float(v) for v in transform.rotation_euler]
        self.linear_velocity = tuple(float(v) for v in transform.linear_velocity)
        self.angular_velocity = tuple(float(v) for v in transform.angular_velocity)
        self.local_positions = ti.Vector.field(3, dtype=ti.f32, shape=self.count)
        self.local_positions.from_numpy(np.asarray(local_positions, dtype=np.float32))

    def update(self, time_seconds: float, dt: float) -> None:
        for axis in range(3):
            self.translation[axis] += self.linear_velocity[axis] * dt
            self.rotation_euler[axis] += self.angular_velocity[axis] * dt

        rotation = rotation_matrix_xyz(tuple(self.rotation_euler))
        self._apply_transform(
            dt,
            self.translation[0],
            self.translation[1],
            self.translation[2],
            float(rotation[0, 0]),
            float(rotation[0, 1]),
            float(rotation[0, 2]),
            float(rotation[1, 0]),
            float(rotation[1, 1]),
            float(rotation[1, 2]),
            float(rotation[2, 0]),
            float(rotation[2, 1]),
            float(rotation[2, 2]),
        )

    @ti.kernel
    def _apply_transform(
        self,
        dt: ti.f32,
        tx: ti.f32,
        ty: ti.f32,
        tz: ti.f32,
        r00: ti.f32,
        r01: ti.f32,
        r02: ti.f32,
        r10: ti.f32,
        r11: ti.f32,
        r12: ti.f32,
        r20: ti.f32,
        r21: ti.f32,
        r22: ti.f32,
    ):
        for local_i in range(self.count):
            i = self.start + local_i
            previous = self.state.x[i]
            local = self.local_positions[local_i]
            current = ti.Vector(
                [
                    r00 * local[0] + r01 * local[1] + r02 * local[2] + tx,
                    r10 * local[0] + r11 * local[1] + r12 * local[2] + ty,
                    r20 * local[0] + r21 * local[1] + r22 * local[2] + tz,
                ]
            )
            self.state.x_prev[i] = previous
            self.state.x[i] = current
            if dt > 0.0:
                self.state.v[i] = (current - previous) / dt
