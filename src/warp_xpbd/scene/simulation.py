"""Single-solver Warp XPBD simulation stepper."""

from __future__ import annotations

from typing import Any, Protocol

from warp_xpbd.collision.pair_contact import ParticlePairContactGenerator
from warp_xpbd.collision.primitive import BoxContactGenerator
from warp_xpbd.collision.spatial_hash import SpatialHash3D
from warp_xpbd.constraints.contact import ContactConstraints
from warp_xpbd.constraints.density import FluidDensityConstraints
from warp_xpbd.constraints.distance import DistanceConstraints
from warp_xpbd.constraints.pair_contact import ParticlePairContactConstraints
from warp_xpbd.constraints.shape_matching import ShapeMatchingConstraints
from warp_xpbd.core.config import SolverConfig
from warp_xpbd.core.integrator import ParticleIntegrator
from warp_xpbd.core.state import SimulationState


class Controller(Protocol):
    def update(self, time_seconds: float, dt: float) -> None: ...


class XPBDSimulation:
    """Warp equivalent of the Taichi solver's documented UPP/XPBD ordering."""

    def __init__(
        self,
        state: SimulationState,
        config: SolverConfig,
        *,
        distance_constraints: DistanceConstraints | None = None,
        triangle_strain_constraints: Any | None = None,
        tetrahedral_strain_constraints: Any | None = None,
        shape_matching_constraints: ShapeMatchingConstraints | None = None,
        grid: SpatialHash3D | None = None,
        density: FluidDensityConstraints | None = None,
        fluid_params: Any | None = None,
        contacts: ContactConstraints | None = None,
        contact_generator: BoxContactGenerator | None = None,
        pair_contacts: ParticlePairContactConstraints | None = None,
        pair_contact_generator: ParticlePairContactGenerator | None = None,
        particle_pair_contact_specs: tuple[Any, ...] = (),
        box_colliders: tuple[Any, ...] = (),
        controllers: tuple[Controller, ...] = (),
        post_predict_controllers: tuple[Controller, ...] = (),
        post_solve_controllers: tuple[Controller, ...] = (),
        grid_origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
        neighbor_search_radius: float = 0.0,
    ):
        self.state = state
        self.config = config
        self.distance_constraints = distance_constraints
        self.triangle_strain_constraints = triangle_strain_constraints
        self.tetrahedral_strain_constraints = tetrahedral_strain_constraints
        self.shape_matching_constraints = shape_matching_constraints
        self.grid = grid
        self.density = density
        self.fluid_params = fluid_params
        self.contacts = contacts
        self.contact_generator = contact_generator
        self.pair_contacts = pair_contacts
        self.pair_contact_generator = pair_contact_generator
        self.particle_pair_contact_specs = particle_pair_contact_specs
        self.box_colliders = box_colliders
        self.controllers = controllers
        self.post_predict_controllers = post_predict_controllers
        self.post_solve_controllers = post_solve_controllers
        self.grid_origin = grid_origin
        self.neighbor_search_radius = float(neighbor_search_radius)
        self.integrator = ParticleIntegrator(state)
        self.step_count = 0
        self.substep_count = 0
        self.time_seconds = 0.0
        self.current_contacts = 0
        self.max_contacts_seen = 0
        self.max_contact_overflows = 0
        self.current_pair_contacts = 0
        self.max_pair_contacts_seen = 0
        self.max_pair_contact_overflows = 0
        self.max_pair_contact_violation = 0.0

    def rebuild_neighbors(self) -> None:
        if self.grid is not None and self.neighbor_search_radius > 0.0:
            self.grid.build(*self.grid_origin, self.neighbor_search_radius)
            self.grid.find_neighbors(
                *self.grid_origin,
                self.neighbor_search_radius,
                self.neighbor_search_radius,
            )

    def solve_contacts(self, dt: float) -> tuple[int, int]:
        if self.contacts is None or self.contact_generator is None:
            self.current_contacts = 0
            return 0, 0
        self.contacts.clear()
        for collider in self.box_colliders:
            self.contact_generator.generate(
                *collider.min_corner,
                *collider.max_corner,
                collider.particle_radius,
                collider.compliance,
                collider.damping_beta,
            )
        count = self.contacts.count()
        overflow = self.contacts.overflows()
        self.current_contacts = count
        self.max_contacts_seen = max(self.max_contacts_seen, count)
        self.max_contact_overflows = max(self.max_contact_overflows, overflow)
        self.contacts.solve(dt)
        return count, overflow

    def solve_particle_pair_contacts(self, dt: float) -> tuple[int, int]:
        if self.pair_contacts is None or self.pair_contact_generator is None:
            self.current_pair_contacts = 0
            return 0, 0
        self.rebuild_neighbors()
        self.pair_contacts.clear()
        for spec in self.particle_pair_contact_specs:
            self.pair_contact_generator.generate(
                spec.phase_a, spec.phase_b, spec.radius_a, spec.radius_b,
                spec.compliance, spec.damping_beta, int(spec.ignore_same_body),
            )
        count = self.pair_contacts.count()
        overflow = self.pair_contacts.overflows()
        self.current_pair_contacts = count
        self.max_pair_contacts_seen = max(self.max_pair_contacts_seen, count)
        self.max_pair_contact_overflows = max(self.max_pair_contact_overflows, overflow)
        self.pair_contacts.solve(dt)
        self.max_pair_contact_violation = max(
            self.max_pair_contact_violation, self.pair_contacts.max_violation()
        )
        return count, overflow

    def solve_density_iteration(self, dt: float) -> None:
        if self.density is None or self.fluid_params is None:
            return
        p = self.fluid_params
        self.rebuild_neighbors()
        self.density.compute_lambdas(
            dt, p.rest_density, p.particle_mass, p.kernel_radius,
            p.density_compliance, p.density_damping_beta, p.phase,
            p.solid_phase, p.solid_particle_mass, p.solid_density_scale,
        )
        self.density.compute_position_deltas(
            p.rest_density, p.particle_mass, p.kernel_radius, p.phase,
            p.solid_phase, p.solid_particle_mass, p.solid_density_scale,
            p.artificial_pressure_k, p.artificial_pressure_delta_q,
        )
        self.density.apply_position_deltas(p.density_sor)

    def step(self) -> None:
        sub_dt = self.config.dt / self.config.substeps
        for _ in range(self.config.substeps):
            for controller in self.controllers:
                controller.update(self.time_seconds, sub_dt)
            self.integrator.predict_positions(sub_dt, self.config.gravity_y)
            for controller in self.post_predict_controllers:
                controller.update(self.time_seconds, sub_dt)
            for constraints in (
                self.density,
                self.distance_constraints,
                self.triangle_strain_constraints,
                self.tetrahedral_strain_constraints,
            ):
                if constraints is not None:
                    constraints.reset_lambdas()
            self.solve_contacts(sub_dt)
            self.solve_particle_pair_contacts(sub_dt)
            for _ in range(self.config.iterations):
                self.solve_density_iteration(sub_dt)
                for constraints in (
                    self.shape_matching_constraints,
                    self.triangle_strain_constraints,
                    self.tetrahedral_strain_constraints,
                ):
                    if constraints is not None:
                        if constraints is self.shape_matching_constraints:
                            constraints.solve()
                        else:
                            constraints.solve(sub_dt)
                if self.distance_constraints is not None:
                    self.distance_constraints.solve(sub_dt)
                self.solve_particle_pair_contacts(sub_dt)
                self.solve_contacts(sub_dt)
            for controller in self.post_solve_controllers:
                controller.update(self.time_seconds, sub_dt)
            self.integrator.update_velocities(sub_dt)
            self.substep_count += 1
            self.time_seconds += sub_dt
        self.step_count += 1

    def compute_densities(self) -> None:
        if self.density is not None and self.fluid_params is not None:
            p = self.fluid_params
            self.rebuild_neighbors()
            self.density.compute_densities(
                p.particle_mass, p.kernel_radius, p.phase, p.solid_phase,
                p.solid_particle_mass, p.solid_density_scale, p.rest_density,
            )

    def cell_overflows(self) -> int:
        return self.grid.cell_overflows() if self.grid else 0

    def neighbor_overflows(self) -> int:
        return self.grid.neighbor_overflows() if self.grid else 0
