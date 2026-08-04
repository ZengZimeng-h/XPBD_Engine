"""Warp equivalents of the Taichi scene controllers."""

from __future__ import annotations

import numpy as np
import warp as wp

from xpbd.geometry.transforms import rotation_matrix_xyz
from xpbd.scene.controllers import LinearKinematicBoxController
from xpbd.scene.specs import AssetTransform, ParticleRange
from warp_xpbd.core.state import SimulationState


@wp.kernel
def _apply_kinematic_transform(
    x: wp.array(dtype=wp.vec3),
    x_prev: wp.array(dtype=wp.vec3),
    velocity: wp.array(dtype=wp.vec3),
    local_positions: wp.array(dtype=wp.vec3),
    start: wp.int32,
    translation: wp.vec3,
    rotation: wp.mat33,
    dt: wp.float32,
):
    local_i = wp.tid()
    i = start + local_i
    previous = x[i]
    current = rotation * local_positions[local_i] + translation
    x_prev[i] = previous
    x[i] = current
    if dt > 0.0:
        velocity[i] = (current - previous) / dt


class KinematicAssetController:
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
        self.rotation_min_euler = transform.rotation_min_euler
        self.rotation_max_euler = transform.rotation_max_euler
        self.local_positions = wp.array(
            np.asarray(local_positions, dtype=np.float32),
            dtype=wp.vec3,
            device=state.device,
        )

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
        rotation = rotation_matrix_xyz(tuple(self.rotation_euler)).astype(np.float32)
        wp.launch(
            _apply_kinematic_transform,
            dim=self.count,
            inputs=[
                self.state.x,
                self.state.x_prev,
                self.state.v,
                self.local_positions,
                self.start,
                wp.vec3(*self.translation),
                wp.mat33(rotation.flatten()),
                dt,
            ],
            device=self.state.device,
        )


@wp.kernel
def _apply_frame_constraint(
    x: wp.array(dtype=wp.vec3),
    local_positions: wp.array(dtype=wp.vec3),
    start: wp.int32,
    count: wp.int32,
    lock_translation: wp.int32,
    lock_rotation: wp.int32,
    anchor_center: wp.vec3,
    requested_rotation: wp.mat33,
):
    center = wp.vec3(0.0)
    for local_i in range(count):
        center += x[start + local_i]
    if count > 0:
        center /= float(count)
    covariance = wp.mat33(0.0)
    for local_i in range(count):
        covariance += wp.outer(
            x[start + local_i] - center, local_positions[local_i]
        )
    u, sigma, v = wp.svd3(covariance)
    current_rotation = u * wp.transpose(v)
    target_center = center
    if lock_translation != 0:
        target_center = anchor_center
    target_rotation = current_rotation
    if lock_rotation != 0:
        target_rotation = requested_rotation
    for local_i in range(count):
        i = start + local_i
        q = local_positions[local_i]
        residual = x[i] - (center + current_rotation * q)
        x[i] = target_center + target_rotation * q + residual


@wp.kernel
def _pin_particle_range(
    x: wp.array(dtype=wp.vec3),
    x_prev: wp.array(dtype=wp.vec3),
    velocity: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=wp.float32),
    rest_positions: wp.array(dtype=wp.vec3),
    start: wp.int32,
):
    local_i = wp.tid()
    i = start + local_i
    position = rest_positions[local_i]
    x[i] = position
    x_prev[i] = position
    velocity[i] = wp.vec3(0.0)
    inv_mass[i] = 0.0


class PinnedParticleRange:
    """Warp equivalent of example-level rigid particle range pinning."""

    def __init__(
        self,
        state: SimulationState,
        particle_range: ParticleRange,
        rest_positions: np.ndarray,
    ):
        self.state = state
        self.start = int(particle_range.start)
        self.count = int(particle_range.count)
        self.rest_positions = wp.array(
            np.asarray(rest_positions, dtype=np.float32),
            dtype=wp.vec3,
            device=state.device,
        )
        self.pin()

    def pin(self) -> None:
        wp.launch(
            _pin_particle_range,
            dim=self.count,
            inputs=[
                self.state.x,
                self.state.x_prev,
                self.state.v,
                self.state.inv_mass,
                self.rest_positions,
                self.start,
            ],
            device=self.state.device,
        )


@wp.kernel
def _apply_range_tilt(
    x: wp.array(dtype=wp.vec3),
    x_prev: wp.array(dtype=wp.vec3),
    velocity: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=wp.float32),
    rest_positions: wp.array(dtype=wp.vec3),
    start: wp.int32,
    pivot: wp.vec3,
    cos_angle: wp.float32,
    sin_angle: wp.float32,
):
    local_i = wp.tid()
    i = start + local_i
    relative = rest_positions[local_i] - pivot
    position = wp.vec3(
        cos_angle * relative[0] - sin_angle * relative[1],
        sin_angle * relative[0] + cos_angle * relative[1],
        relative[2],
    ) + pivot
    x[i] = position
    x_prev[i] = position
    velocity[i] = wp.vec3(0.0)
    inv_mass[i] = 0.0


class KinematicRangeTiltDriver:
    """Warp version of the pouring example's pinned keyframe tilt driver."""

    def __init__(
        self,
        state: SimulationState,
        particle_range: ParticleRange,
        rest_positions: np.ndarray,
        pivot: tuple[float, float, float],
        start_time: float,
        duration: float,
        max_angle_degrees: float,
    ):
        self.state = state
        self.start = int(particle_range.start)
        self.count = int(particle_range.count)
        self.pivot = tuple(float(value) for value in pivot)
        self.start_time = float(start_time)
        self.duration = max(float(duration), 1.0e-6)
        self.max_angle = np.deg2rad(float(max_angle_degrees))
        self.rest_positions = wp.array(
            np.asarray(rest_positions, dtype=np.float32),
            dtype=wp.vec3,
            device=state.device,
        )
        self.apply(0.0)

    def apply(self, time_seconds: float) -> None:
        u = (float(time_seconds) - self.start_time) / self.duration
        u = min(1.0, max(0.0, u))
        smooth_u = u * u * (3.0 - 2.0 * u)
        angle = -self.max_angle * smooth_u
        wp.launch(
            _apply_range_tilt,
            dim=self.count,
            inputs=[
                self.state.x,
                self.state.x_prev,
                self.state.v,
                self.state.inv_mass,
                self.rest_positions,
                self.start,
                wp.vec3(*self.pivot),
                float(np.cos(angle)),
                float(np.sin(angle)),
            ],
            device=self.state.device,
        )


class SoftBodyFrameController:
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
        local = np.asarray(local_positions, dtype=np.float32)
        local_center = local.mean(axis=0)
        initial_rotation = rotation_matrix_xyz(self.initial_rotation_euler)
        anchor = initial_rotation @ local_center + np.asarray(transform.translation)
        self.anchor_translation = tuple(float(v) for v in anchor)
        self.local_positions = wp.array(
            local - local_center,
            dtype=wp.vec3,
            device=state.device,
        )

    def update(self, time_seconds: float, dt: float) -> None:
        target_euler = tuple(
            self.initial_rotation_euler[i] + self.angular_velocity[i] * time_seconds
            for i in range(3)
        )
        rotation = rotation_matrix_xyz(target_euler).astype(np.float32)
        wp.launch(
            _apply_frame_constraint,
            dim=1,
            inputs=[
                self.state.x,
                self.local_positions,
                self.start,
                self.count,
                int(self.lock_translation),
                int(self.lock_rotation),
                wp.vec3(*self.anchor_translation),
                wp.mat33(rotation.flatten()),
            ],
            device=self.state.device,
        )


__all__ = [
    "KinematicAssetController",
    "KinematicRangeTiltDriver",
    "LinearKinematicBoxController",
    "PinnedParticleRange",
    "SoftBodyFrameController",
]
