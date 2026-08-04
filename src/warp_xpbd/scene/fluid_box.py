"""A complete CUDA Warp XPBD/PBF fluid-in-box simulation slice."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from warp_xpbd.collision.primitive import BoxContactGenerator
from warp_xpbd.collision.spatial_hash import SpatialHash3D
from warp_xpbd.constraints.contact import ContactConstraints
from warp_xpbd.constraints.density import FluidDensityConstraints
from warp_xpbd.core.integrator import ParticleIntegrator
from warp_xpbd.core.runtime import init_warp_cuda
from warp_xpbd.core.state import SimulationState


@dataclass(frozen=True)
class FluidBoxConfig:
    shape: tuple[int, int, int] = (6, 8, 6)
    spacing: float = 0.06
    origin: tuple[float, float, float] = (-0.45, 0.55, -0.15)
    particle_mass: float = 0.02
    particle_radius: float = 0.026
    kernel_radius: float = 0.13
    dt: float = 1.0 / 120.0
    substeps: int = 2
    iterations: int = 4
    gravity_y: float = -9.81
    density_compliance: float = 1.0e-4
    density_damping_beta: float = 0.0
    density_sor: float = 0.1
    artificial_pressure_k: float = 0.0
    artificial_pressure_delta_q: float = 0.3
    box_min: tuple[float, float, float] = (-0.6, 0.0, -0.4)
    box_max: tuple[float, float, float] = (0.6, 1.35, 0.4)
    contact_compliance: float = 0.0
    contact_damping_beta: float = 0.0
    fluid_phase: int = 1
    solid_phase: int = 2
    solid_density_scale: float = 1.0


def _box_boundary_particles(config: FluidBoxConfig) -> np.ndarray:
    """Sample all six box faces at fluid spacing, without duplicate edges."""

    lo = np.asarray(config.box_min, dtype=np.float64)
    hi = np.asarray(config.box_max, dtype=np.float64)
    axes: list[np.ndarray] = []
    for axis in range(3):
        count = max(2, int(np.ceil((hi[axis] - lo[axis]) / config.spacing)) + 1)
        axes.append(np.linspace(lo[axis], hi[axis], count, dtype=np.float64))
    points: list[tuple[float, float, float]] = []
    seen: set[tuple[float, float, float]] = set()
    for iz, z in enumerate(axes[2]):
        for iy, y in enumerate(axes[1]):
            for ix, x in enumerate(axes[0]):
                if (
                    ix in (0, len(axes[0]) - 1)
                    or iy in (0, len(axes[1]) - 1)
                    or iz in (0, len(axes[2]) - 1)
                ):
                    key = (round(float(x), 7), round(float(y), 7), round(float(z), 7))
                    if key not in seen:
                        seen.add(key)
                        points.append(key)
    return np.asarray(points, dtype=np.float32)


def _poly6_reference(r2: float, h: float) -> float:
    if r2 >= h * h:
        return 0.0
    q = h * h - r2
    h3 = h * h * h
    return 1.566681471060845 * q * q * q / (h3 * h3 * h3)


def reference_rest_density(spacing: float, h: float, mass: float) -> float:
    extent = int(np.ceil(h / spacing))
    rho = 0.0
    for iz in range(-extent, extent + 1):
        for iy in range(-extent, extent + 1):
            for ix in range(-extent, extent + 1):
                r2 = spacing * spacing * float(ix * ix + iy * iy + iz * iz)
                rho += mass * _poly6_reference(r2, h)
    return rho


class WarpFluidBoxSimulation:
    """Warp-native fluid state, constraints, collision, and step ordering."""

    def __init__(self, config: FluidBoxConfig = FluidBoxConfig()):
        self.config = config
        self.device = init_warp_cuda()
        nx, ny, nz = config.shape
        self.fluid_count = nx * ny * nz

        fluid_positions = np.empty((self.fluid_count, 3), dtype=np.float32)
        cursor = 0
        for iz in range(nz):
            for iy in range(ny):
                for ix in range(nx):
                    fluid_positions[cursor] = (
                        config.origin[0] + ix * config.spacing,
                        config.origin[1] + iy * config.spacing,
                        config.origin[2] + iz * config.spacing,
                    )
                    cursor += 1
        boundary_positions = _box_boundary_particles(config)
        self.boundary_count = len(boundary_positions)
        positions = np.concatenate((fluid_positions, boundary_positions))
        count = len(positions)
        self.state = SimulationState(count, self.device)
        inv_mass = np.zeros(count, dtype=np.float32)
        inv_mass[: self.fluid_count] = 1.0 / config.particle_mass
        phases = np.full(count, config.solid_phase, dtype=np.int32)
        phases[: self.fluid_count] = config.fluid_phase
        body_ids = np.zeros(count, dtype=np.int32)
        body_ids[: self.fluid_count] = -1
        support = np.zeros(count, dtype=np.float32)
        support[self.fluid_count :] = 1.0
        self.state.upload_particles(
            positions,
            inv_mass,
            phases,
            body_ids,
            support,
        )

        self.integrator = ParticleIntegrator(self.state)
        self.grid = SpatialHash3D(self.state, (32, 32, 32))
        self.density = FluidDensityConstraints(self.state, self.grid)
        self.contacts = ContactConstraints(self.fluid_count * 6, self.state)
        self.contact_generator = BoxContactGenerator(self.state, self.contacts)
        self.rest_density = reference_rest_density(
            config.spacing, config.kernel_radius, config.particle_mass
        )
        self.step_count = 0
        self.max_contacts_seen = 0
        self.max_contact_overflows = 0

    def _rebuild_grid(self) -> None:
        c = self.config
        self.grid.build(*c.box_min, c.kernel_radius)

    def _solve_contacts(self, dt: float) -> None:
        c = self.config
        self.contacts.clear()
        self.contact_generator.generate(
            *c.box_min,
            *c.box_max,
            c.particle_radius,
            c.contact_compliance,
            c.contact_damping_beta,
        )
        self.max_contacts_seen = max(self.max_contacts_seen, self.contacts.count())
        self.max_contact_overflows = max(
            self.max_contact_overflows, self.contacts.overflows()
        )
        self.contacts.solve(dt)

    def step(self) -> None:
        c = self.config
        sub_dt = c.dt / c.substeps
        for _ in range(c.substeps):
            self.integrator.predict_positions(sub_dt, c.gravity_y)
            self.density.reset_lambdas()
            for _ in range(c.iterations):
                self._rebuild_grid()
                self.density.compute_lambdas(
                    sub_dt,
                    self.rest_density,
                    c.particle_mass,
                    c.kernel_radius,
                    c.density_compliance,
                    c.density_damping_beta,
                    c.fluid_phase,
                    c.solid_phase,
                    c.particle_mass,
                    c.solid_density_scale,
                )
                self.density.compute_position_deltas(
                    self.rest_density,
                    c.particle_mass,
                    c.kernel_radius,
                    c.fluid_phase,
                    c.solid_phase,
                    c.particle_mass,
                    c.solid_density_scale,
                    c.artificial_pressure_k,
                    c.artificial_pressure_delta_q,
                )
                self.density.apply_position_deltas(c.density_sor)
                self._solve_contacts(sub_dt)
            self.integrator.update_velocities(sub_dt)
        self.step_count += 1

    def positions_numpy(self) -> np.ndarray:
        return self.state.positions_numpy()[: self.fluid_count]

    def density_stats(self) -> dict[str, float]:
        self._rebuild_grid()
        self.density.compute_densities(
            self.config.particle_mass,
            self.config.kernel_radius,
            self.config.fluid_phase,
            self.config.solid_phase,
            self.config.particle_mass,
            self.config.solid_density_scale,
            self.rest_density,
        )
        values = self.density.density.numpy()[: self.fluid_count]
        error = np.abs(values / self.rest_density - 1.0)
        violation = np.maximum(values / self.rest_density - 1.0, 0.0)
        return {
            "avg_density_error": float(error.mean()),
            "max_density_error": float(error.max()),
            "avg_density_violation": float(violation.mean()),
            "max_density_violation": float(violation.max()),
        }
