"""Single-solver XPBD simulation stepper."""

from __future__ import annotations

from xpbd.collision.pair_contact import ParticlePairContactGenerator
from xpbd.collision.primitive import BoxContactGenerator
from xpbd.collision.spatial_hash import SpatialHash3D
from xpbd.constraints.contact import ContactConstraints
from xpbd.constraints.density import FluidDensityConstraints
from xpbd.constraints.distance import DistanceConstraints
from xpbd.constraints.pair_contact import ParticlePairContactConstraints
from xpbd.constraints.shape_matching import ShapeMatchingConstraints
from xpbd.constraints.tetra_strain import TetrahedralStrainConstraints
from xpbd.constraints.triangle_strain import TriangleStrainConstraints
from xpbd.core.config import SolverConfig
from xpbd.core.integrator import ParticleIntegrator
from xpbd.core.state import SimulationState
from xpbd.scene.controllers import SceneController
from xpbd.scene.specs import BoxColliderState, FluidParams, ParticlePairContactSpec, Vec3


class XPBDSimulation:
    """Thin XPBD-only stepper that preserves the paper's solve ordering."""

    def __init__(
        self,
        state: SimulationState,
        config: SolverConfig,
        *,
        distance_constraints: DistanceConstraints | None = None,
        triangle_strain_constraints: TriangleStrainConstraints | None = None,
        tetrahedral_strain_constraints: TetrahedralStrainConstraints | None = None,
        shape_matching_constraints: ShapeMatchingConstraints | None = None,
        grid: SpatialHash3D | None = None,
        density: FluidDensityConstraints | None = None,
        fluid_params: FluidParams | None = None,
        contacts: ContactConstraints | None = None,
        contact_generator: BoxContactGenerator | None = None,
        pair_contacts: ParticlePairContactConstraints | None = None,
        pair_contact_generator: ParticlePairContactGenerator | None = None,
        particle_pair_contact_specs: tuple[ParticlePairContactSpec, ...] = (),
        box_colliders: tuple[BoxColliderState, ...] = (),
        controllers: tuple[SceneController, ...] = (),
        post_predict_controllers: tuple[SceneController, ...] = (),
        post_solve_controllers: tuple[SceneController, ...] = (),
        grid_origin: Vec3 = (0.0, 0.0, 0.0),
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
        if self.grid is None or self.neighbor_search_radius <= 0.0:
            return

        origin = self.grid_origin
        h = self.neighbor_search_radius
        self.grid.clear()
        self.grid.build(origin[0], origin[1], origin[2], h)
        self.grid.find_neighbors(origin[0], origin[1], origin[2], h, h)

    def solve_contacts(self, dt: float) -> tuple[int, int]:
        if (
            self.contacts is None
            or self.contact_generator is None
            or len(self.box_colliders) == 0
        ):
            self.current_contacts = 0
            return 0, 0

        self.contacts.clear()
        for collider in self.box_colliders:
            min_corner = collider.min_corner
            max_corner = collider.max_corner
            self.contact_generator.generate(
                min_corner[0],
                min_corner[1],
                min_corner[2],
                max_corner[0],
                max_corner[1],
                max_corner[2],
                collider.particle_radius,
                collider.compliance,
                collider.damping_beta,
            )

        contact_count = self.contacts.count()
        overflow_count = self.contacts.overflows()
        self.current_contacts = contact_count
        self.max_contacts_seen = max(self.max_contacts_seen, contact_count)
        self.max_contact_overflows = max(self.max_contact_overflows, overflow_count)
        self.contacts.solve(dt)
        return contact_count, overflow_count

    def solve_particle_pair_contacts(self, dt: float) -> tuple[int, int]:
        if (
            self.pair_contacts is None
            or self.pair_contact_generator is None
            or len(self.particle_pair_contact_specs) == 0
        ):
            self.current_pair_contacts = 0
            return 0, 0

        self.rebuild_neighbors()
        self.pair_contacts.clear()
        for spec in self.particle_pair_contact_specs:
            self.pair_contact_generator.generate(
                spec.phase_a,
                spec.phase_b,
                spec.radius_a,
                spec.radius_b,
                spec.compliance,
                spec.damping_beta,
                1 if spec.ignore_same_body else 0,
            )

        contact_count = self.pair_contacts.count()
        overflow_count = self.pair_contacts.overflows()
        self.current_pair_contacts = contact_count
        self.max_pair_contacts_seen = max(self.max_pair_contacts_seen, contact_count)
        self.max_pair_contact_overflows = max(
            self.max_pair_contact_overflows,
            overflow_count,
        )
        self.pair_contacts.solve(dt)
        self.max_pair_contact_violation = max(
            self.max_pair_contact_violation,
            float(self.pair_contacts.max_violation()),
        )
        return contact_count, overflow_count

    def solve_density_iteration(self, dt: float) -> None:
        if self.density is None or self.fluid_params is None:
            return

        self.rebuild_neighbors()
        self.density.compute_lambdas(
            dt,
            self.fluid_params.rest_density,
            self.fluid_params.particle_mass,
            self.fluid_params.kernel_radius,
            self.fluid_params.density_compliance,
            self.fluid_params.density_damping_beta,
            self.fluid_params.phase,
            self.fluid_params.solid_phase,
            self.fluid_params.solid_particle_mass,
            self.fluid_params.solid_density_scale,
        )
        self.density.compute_position_deltas(
            self.fluid_params.rest_density,
            self.fluid_params.particle_mass,
            self.fluid_params.kernel_radius,
            self.fluid_params.phase,
            self.fluid_params.solid_phase,
            self.fluid_params.solid_particle_mass,
            self.fluid_params.solid_density_scale,
            self.fluid_params.artificial_pressure_k,
            self.fluid_params.artificial_pressure_delta_q,
        )
        self.density.apply_position_deltas(self.fluid_params.density_sor)

    def step(self) -> None:
        sub_dt = self.config.dt / self.config.substeps

        for _ in range(self.config.substeps):
            for controller in self.controllers:
                controller.update(self.time_seconds, sub_dt)

            self.integrator.predict_positions(sub_dt, self.config.gravity_y)
            for controller in self.post_predict_controllers:
                controller.update(self.time_seconds, sub_dt)

            if self.density is not None:
                self.density.reset_lambdas()
            if self.distance_constraints is not None:
                self.distance_constraints.reset_lambdas()
            if self.triangle_strain_constraints is not None:
                self.triangle_strain_constraints.reset_lambdas()
            if self.tetrahedral_strain_constraints is not None:
                self.tetrahedral_strain_constraints.reset_lambdas()

            self.solve_contacts(sub_dt)
            self.solve_particle_pair_contacts(sub_dt)

            for _ in range(self.config.iterations):
                self.solve_density_iteration(sub_dt)
                if self.shape_matching_constraints is not None:
                    self.shape_matching_constraints.solve()
                if self.triangle_strain_constraints is not None:
                    self.triangle_strain_constraints.solve(sub_dt)
                if self.tetrahedral_strain_constraints is not None:
                    self.tetrahedral_strain_constraints.solve(sub_dt)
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
        if self.density is None or self.fluid_params is None:
            return

        self.rebuild_neighbors()
        self.density.compute_densities(
            self.fluid_params.particle_mass,
            self.fluid_params.kernel_radius,
            self.fluid_params.phase,
            self.fluid_params.solid_phase,
            self.fluid_params.solid_particle_mass,
            self.fluid_params.solid_density_scale,
        )

    def cell_overflows(self) -> int:
        if self.grid is None:
            return 0
        return self.grid.cell_overflows()

    def neighbor_overflows(self) -> int:
        if self.grid is None:
            return 0
        return self.grid.neighbor_overflows()
