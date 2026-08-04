"""Global particle state stored in NVIDIA Warp CUDA arrays."""

from __future__ import annotations

import numpy as np
import warp as wp


class SimulationState:
    """Preallocated particle state matching the Taichi core's main fields."""

    def __init__(self, max_particles: int, device: wp.context.Device):
        if max_particles < 1:
            raise ValueError("max_particles must be at least 1")
        if not device.is_cuda:
            raise ValueError("SimulationState requires a CUDA device")

        self.max_particles = int(max_particles)
        self.device = device
        self.particle_count = 0
        self.x = wp.zeros(self.max_particles, dtype=wp.vec3, device=device)
        self.x_prev = wp.zeros(self.max_particles, dtype=wp.vec3, device=device)
        self.v = wp.zeros(self.max_particles, dtype=wp.vec3, device=device)
        self.inv_mass = wp.zeros(self.max_particles, dtype=wp.float32, device=device)
        self.phase = wp.zeros(self.max_particles, dtype=wp.int32, device=device)
        self.body_id = wp.full(
            self.max_particles, value=-1, dtype=wp.int32, device=device
        )
        self.density_support_scale = wp.zeros(
            self.max_particles, dtype=wp.float32, device=device
        )

    def clear(self) -> None:
        self.particle_count = 0
        self.x.zero_()
        self.x_prev.zero_()
        self.v.zero_()
        self.inv_mass.zero_()
        self.phase.zero_()
        self.body_id.fill_(-1)
        self.density_support_scale.zero_()

    def upload_particles(
        self,
        positions: np.ndarray,
        inv_masses: np.ndarray,
        phases: np.ndarray | None = None,
        body_ids: np.ndarray | None = None,
        density_support_scales: np.ndarray | None = None,
    ) -> None:
        positions = np.asarray(positions, dtype=np.float32)
        inv_masses = np.asarray(inv_masses, dtype=np.float32)
        count = len(positions)
        if positions.shape != (count, 3):
            raise ValueError("positions must have shape (n, 3)")
        if inv_masses.shape != (count,):
            raise ValueError("inv_masses must have shape (n,)")
        if count > self.max_particles:
            raise ValueError("too many particles for SimulationState capacity")

        full_positions = np.zeros((self.max_particles, 3), dtype=np.float32)
        full_inv_masses = np.zeros(self.max_particles, dtype=np.float32)
        full_phases = np.zeros(self.max_particles, dtype=np.int32)
        full_body_ids = np.full(self.max_particles, -1, dtype=np.int32)
        full_density_support = np.zeros(self.max_particles, dtype=np.float32)
        full_positions[:count] = positions
        full_inv_masses[:count] = inv_masses
        if phases is not None:
            phases = np.asarray(phases, dtype=np.int32)
            if phases.shape != (count,):
                raise ValueError("phases must have shape (n,)")
            full_phases[:count] = phases
        if body_ids is not None:
            body_ids = np.asarray(body_ids, dtype=np.int32)
            if body_ids.shape != (count,):
                raise ValueError("body_ids must have shape (n,)")
            full_body_ids[:count] = body_ids
        if density_support_scales is not None:
            density_support_scales = np.asarray(
                density_support_scales, dtype=np.float32
            )
            if density_support_scales.shape != (count,):
                raise ValueError("density_support_scales must have shape (n,)")
            full_density_support[:count] = density_support_scales

        self.x = wp.array(full_positions, dtype=wp.vec3, device=self.device)
        self.x_prev = wp.array(full_positions, dtype=wp.vec3, device=self.device)
        self.v.zero_()
        self.inv_mass = wp.array(full_inv_masses, dtype=wp.float32, device=self.device)
        self.phase = wp.array(full_phases, dtype=wp.int32, device=self.device)
        self.body_id = wp.array(full_body_ids, dtype=wp.int32, device=self.device)
        self.density_support_scale = wp.array(
            full_density_support, dtype=wp.float32, device=self.device
        )
        self.particle_count = count

    def count(self) -> int:
        return self.particle_count

    def positions_numpy(self) -> np.ndarray:
        return self.x.numpy()[: self.particle_count]

    def velocities_numpy(self) -> np.ndarray:
        return self.v.numpy()[: self.particle_count]
