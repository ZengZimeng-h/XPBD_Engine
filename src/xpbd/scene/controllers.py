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
        self.angular_velocity = [float(v) for v in transform.angular_velocity]
        self.rotation_min_euler = (
            tuple(float(v) for v in transform.rotation_min_euler)
            if transform.rotation_min_euler is not None
            else None
        )
        self.rotation_max_euler = (
            tuple(float(v) for v in transform.rotation_max_euler)
            if transform.rotation_max_euler is not None
            else None
        )
        self.local_positions = ti.Vector.field(3, dtype=ti.f32, shape=self.count)
        self.local_positions.from_numpy(np.asarray(local_positions, dtype=np.float32))

    def update(self, time_seconds: float, dt: float) -> None:
        for axis in range(3):
            self.translation[axis] += self.linear_velocity[axis] * dt
            angle = self.rotation_euler[axis] + self.angular_velocity[axis] * dt
            if self.rotation_min_euler is not None and angle < self.rotation_min_euler[axis]:
                angle = self.rotation_min_euler[axis]
                if self.angular_velocity[axis] < 0.0:
                    self.angular_velocity[axis] = 0.0
            if self.rotation_max_euler is not None and angle > self.rotation_max_euler[axis]:
                angle = self.rotation_max_euler[axis]
                if self.angular_velocity[axis] > 0.0:
                    self.angular_velocity[axis] = 0.0
            self.rotation_euler[axis] = angle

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


@ti.data_oriented
class SoftBodyFrameController:
    """Constrain a soft body's rigid frame while preserving deformation.

    The controller computes the current best-fit rigid frame from the asset's
    rest-local samples, extracts the deformation residual, then rewrites only
    the global frame component. This keeps the body represented by dynamic
    particles and UPP shape matching while allowing scene-level constraints
    such as a fixed center or a fixed receiving-cup frame.
    """

    def __init__(
        self,
        *,
        state: SimulationState,
        particle_range: ParticleRange,
        local_positions: np.ndarray,
        transform: AssetTransform,
        lock_translation: bool,
        lock_rotation: bool,
    ):
        self.state = state
        self.start = int(particle_range.start)
        self.count = int(particle_range.count)
        self.lock_translation = bool(lock_translation)
        self.lock_rotation = bool(lock_rotation)
        self.initial_rotation_euler = tuple(float(v) for v in transform.rotation_euler)
        self.angular_velocity = tuple(float(v) for v in transform.angular_velocity)
        local_array = np.asarray(local_positions, dtype=np.float32)
        local_center = local_array.mean(axis=0)
        initial_rotation = rotation_matrix_xyz(self.initial_rotation_euler)
        anchor_translation = np.asarray(transform.translation, dtype=np.float32)
        anchor_center = initial_rotation @ local_center + anchor_translation
        self.anchor_translation = tuple(float(v) for v in anchor_center)
        self.local_positions = ti.Vector.field(3, dtype=ti.f32, shape=self.count)
        self.local_positions.from_numpy(local_array - local_center[None, :])

    def update(self, time_seconds: float, dt: float) -> None:
        target_euler = (
            self.initial_rotation_euler[0] + self.angular_velocity[0] * time_seconds,
            self.initial_rotation_euler[1] + self.angular_velocity[1] * time_seconds,
            self.initial_rotation_euler[2] + self.angular_velocity[2] * time_seconds,
        )
        rotation = rotation_matrix_xyz(target_euler)
        self._apply_frame_constraint(
            1 if self.lock_translation else 0,
            1 if self.lock_rotation else 0,
            self.anchor_translation[0],
            self.anchor_translation[1],
            self.anchor_translation[2],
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
    def _apply_frame_constraint(
        self,
        lock_translation: ti.i32,
        lock_rotation: ti.i32,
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
        center = ti.Vector([0.0, 0.0, 0.0])
        for local_i in range(self.count):
            center += self.state.x[self.start + local_i]
        if self.count > 0:
            center /= ti.cast(self.count, ti.f32)

        covariance = ti.Matrix(
            [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ],
            ti.f32,
        )
        for local_i in range(self.count):
            i = self.start + local_i
            p = self.state.x[i] - center
            q = self.local_positions[local_i]
            covariance[0, 0] += p[0] * q[0]
            covariance[0, 1] += p[0] * q[1]
            covariance[0, 2] += p[0] * q[2]
            covariance[1, 0] += p[1] * q[0]
            covariance[1, 1] += p[1] * q[1]
            covariance[1, 2] += p[1] * q[2]
            covariance[2, 0] += p[2] * q[0]
            covariance[2, 1] += p[2] * q[1]
            covariance[2, 2] += p[2] * q[2]

        current_rotation, _ = ti.polar_decompose(covariance, ti.f32)
        target_center = center
        if lock_translation != 0:
            target_center = ti.Vector([tx, ty, tz])

        target_rotation = current_rotation
        if lock_rotation != 0:
            target_rotation = ti.Matrix(
                [
                    [r00, r01, r02],
                    [r10, r11, r12],
                    [r20, r21, r22],
                ],
                ti.f32,
            )

        for local_i in range(self.count):
            i = self.start + local_i
            q = self.local_positions[local_i]
            current_frame_pos = center + current_rotation @ q
            residual = self.state.x[i] - current_frame_pos
            self.state.x[i] = target_center + target_rotation @ q + residual
