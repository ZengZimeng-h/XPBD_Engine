"""UPP shape-matching rigid/soft groups in NVIDIA Warp."""

from __future__ import annotations

import numpy as np
import warp as wp

from warp_xpbd.core.state import SimulationState


@wp.kernel
def _solve_shape_groups(
    x: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=wp.float32),
    group_start: wp.array(dtype=wp.int32),
    group_particle_count: wp.array(dtype=wp.int32),
    stiffness: wp.array(dtype=wp.float32),
    rest_local: wp.array(dtype=wp.vec3),
):
    g = wp.tid()
    start = group_start[g]
    count = group_particle_count[g]
    center = wp.vec3(0.0)
    for local_i in range(count):
        center += x[start + local_i]
    if count > 0:
        center /= float(count)

    covariance = wp.mat33(0.0)
    for local_i in range(count):
        i = start + local_i
        covariance += wp.outer(x[i] - center, rest_local[i])
    u, sigma, v = wp.svd3(covariance)
    rotation = u * wp.transpose(v)
    if wp.determinant(rotation) < 0.0:
        u = wp.mat33(
            u[0, 0], u[0, 1], -u[0, 2],
            u[1, 0], u[1, 1], -u[1, 2],
            u[2, 0], u[2, 1], -u[2, 2],
        )
        rotation = u * wp.transpose(v)
    k = wp.clamp(stiffness[g], 0.0, 1.0)
    for local_i in range(count):
        i = start + local_i
        if inv_mass[i] > 0.0:
            goal = center + rotation * rest_local[i]
            x[i] += k * (goal - x[i])


class ShapeMatchingConstraints:
    def __init__(
        self,
        *,
        max_groups: int,
        max_particles_per_group: int,
        state: SimulationState,
    ):
        self.max_groups = int(max_groups)
        self.max_particles_per_group = int(max_particles_per_group)
        self.state = state
        self.group_count = 0
        d = state.device
        self.group_start = wp.zeros(max_groups, dtype=wp.int32, device=d)
        self.group_particle_count = wp.zeros(max_groups, dtype=wp.int32, device=d)
        self.stiffness = wp.zeros(max_groups, dtype=wp.float32, device=d)
        self.rest_local = wp.zeros(state.max_particles, dtype=wp.vec3, device=d)

    def upload(
        self,
        group_starts: np.ndarray,
        group_counts: np.ndarray,
        stiffness: np.ndarray,
        rest_local: np.ndarray,
    ) -> None:
        count = len(group_starts)
        if count > self.max_groups:
            raise ValueError("too many shape matching groups")
        def pad(values: np.ndarray, size: int, dtype: np.dtype) -> np.ndarray:
            result = np.zeros(size, dtype=dtype)
            result[:len(values)] = values
            return result
        d = self.state.device
        self.group_start = wp.array(pad(group_starts, self.max_groups, np.int32), device=d)
        self.group_particle_count = wp.array(pad(group_counts, self.max_groups, np.int32), device=d)
        self.stiffness = wp.array(pad(stiffness, self.max_groups, np.float32), device=d)
        local = np.zeros((self.state.max_particles, 3), dtype=np.float32)
        local[:len(rest_local)] = rest_local
        self.rest_local = wp.array(local, dtype=wp.vec3, device=d)
        self.group_count = count

    def clear(self) -> None:
        self.group_count = 0
        self.group_start.zero_()
        self.group_particle_count.zero_()
        self.stiffness.zero_()
        self.rest_local.zero_()

    def solve(self) -> None:
        if self.group_count:
            wp.launch(
                _solve_shape_groups,
                dim=self.group_count,
                inputs=[
                    self.state.x, self.state.inv_mass, self.group_start,
                    self.group_particle_count, self.stiffness, self.rest_local,
                ],
                device=self.state.device,
            )

    def count(self) -> int:
        return self.group_count
