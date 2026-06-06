"""Lightweight XPBD-only scene assembly API."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from xpbd.collision.pair_contact import ParticlePairContactGenerator
from xpbd.collision.primitive import BoxContactGenerator
from xpbd.collision.spatial_hash import SpatialHash3D
from xpbd.constraints.contact import ContactConstraints
from xpbd.constraints.density import FluidDensityConstraints
from xpbd.constraints.distance import DistanceConstraints
from xpbd.constraints.pair_contact import ParticlePairContactConstraints
from xpbd.constraints.shape_matching import ShapeMatchingConstraints
from xpbd.core.config import SolverConfig
from xpbd.core.state import SimulationState
from xpbd.geometry.mesh_sampling import sample_mesh_particles
from xpbd.scene.controllers import (
    KinematicAssetController,
    LinearKinematicBoxController,
    SceneController,
)
from xpbd.scene.simulation import XPBDSimulation
from xpbd.scene.specs import (
    AssetTransform,
    BoxColliderState,
    ColliderHandle,
    DistanceConstraintSpec,
    ElasticBoxSpec,
    EntityHandle,
    FluidBlockSpec,
    FluidDensitySupportSpec,
    FluidParams,
    KinematicBoxColliderSpec,
    KinematicTransform,
    ParticleLatticeSpec,
    ParticlePairContactSpec,
    ParticleRange,
    SceneConfig,
    ShapeMatchingAssetSpec,
    ShapeMatchingConstraintSpec,
    StaticBoxColliderSpec,
    Vec3,
)


class Scene:
    """Small scene facade for one XPBD simulation."""

    def __init__(self, config: SceneConfig | SolverConfig | None = None):
        if config is None:
            self.config = SceneConfig()
        elif isinstance(config, SolverConfig):
            self.config = SceneConfig(solver=config)
        else:
            self.config = config

        self._particle_specs: list[tuple[EntityHandle, ParticleLatticeSpec]] = []
        self._elastic_box_specs: list[tuple[EntityHandle, ElasticBoxSpec]] = []
        self._asset_specs: list[tuple[EntityHandle, ShapeMatchingAssetSpec]] = []
        self._fluid_specs: list[tuple[EntityHandle, FluidBlockSpec]] = []
        self._fluid_density_support_specs: list[FluidDensitySupportSpec] = []
        self._distance_specs: list[DistanceConstraintSpec] = []
        self._particle_pair_contact_specs: list[ParticlePairContactSpec] = []
        self._static_colliders: list[tuple[ColliderHandle, StaticBoxColliderSpec]] = []
        self._kinematic_colliders: list[tuple[ColliderHandle, KinematicBoxColliderSpec]] = []
        self._built = False
        self.state: SimulationState | None = None
        self.simulation: XPBDSimulation | None = None

    def add_particle_lattice(
        self,
        *,
        shape: tuple[int, int, int],
        origin: Vec3,
        spacing: float,
        particle_mass: float,
        phase: int = 0,
        name: str | None = None,
    ) -> EntityHandle:
        self._require_unbuilt()
        handle = EntityHandle(name or self._next_name("particles"))
        spec = ParticleLatticeSpec(shape, origin, spacing, particle_mass, phase)
        self._particle_specs.append((handle, spec))
        return handle

    def add_fluid_block(
        self,
        *,
        shape: tuple[int, int, int],
        origin: Vec3,
        spacing: float,
        particle_mass: float,
        particle_radius: float,
        kernel_radius: float,
        density_compliance: float,
        rest_density: float | None = None,
        density_sor: float = 1.0,
        density_damping_beta: float = 0.0,
        artificial_pressure_k: float = 1.0e-5,
        artificial_pressure_delta_q: float = 0.1,
        phase: int = 1,
        name: str | None = None,
    ) -> EntityHandle:
        self._require_unbuilt()
        handle = EntityHandle(name or self._next_name("fluid"))
        spec = FluidBlockSpec(
            shape=shape,
            origin=origin,
            spacing=spacing,
            particle_mass=particle_mass,
            particle_radius=particle_radius,
            kernel_radius=kernel_radius,
            density_compliance=density_compliance,
            rest_density=rest_density,
            density_sor=density_sor,
            density_damping_beta=density_damping_beta,
            artificial_pressure_k=artificial_pressure_k,
            artificial_pressure_delta_q=artificial_pressure_delta_q,
            phase=phase,
        )
        self._fluid_specs.append((handle, spec))
        return handle

    def add_fluid_density_support(
        self,
        *,
        phase: int,
        particle_mass: float,
        sampling_scale: float = 1.0,
    ) -> None:
        self._require_unbuilt()
        self._fluid_density_support_specs.append(
            FluidDensitySupportSpec(
                phase=phase,
                particle_mass=particle_mass,
                sampling_scale=sampling_scale,
            )
        )

    def add_elastic_box(
        self,
        *,
        min_corner: Vec3,
        max_corner: Vec3,
        spacing: float,
        particle_mass: float,
        stretch_compliance: float,
        bend_compliance: float,
        stretch_damping_beta: float = 0.0,
        bend_damping_beta: float = 0.0,
        phase: int = 2,
        fix_bottom: bool = True,
        name: str | None = None,
    ) -> EntityHandle:
        self._require_unbuilt()
        handle = EntityHandle(name or self._next_name("elastic_box"))
        spec = ElasticBoxSpec(
            min_corner=min_corner,
            max_corner=max_corner,
            spacing=spacing,
            particle_mass=particle_mass,
            stretch_compliance=stretch_compliance,
            bend_compliance=bend_compliance,
            stretch_damping_beta=stretch_damping_beta,
            bend_damping_beta=bend_damping_beta,
            phase=phase,
            fix_bottom=fix_bottom,
        )
        self._elastic_box_specs.append((handle, spec))
        return handle

    def add_rigid_asset(
        self,
        *,
        path: str,
        sampling_mode: str = "solid",
        spacing: float,
        particle_mass: float,
        particle_radius: float,
        phase: int = 2,
        motion: str = "dynamic",
        transform: AssetTransform | None = None,
        shape_matching_stiffness: float = 1.0,
        name: str | None = None,
    ) -> EntityHandle:
        self._require_unbuilt()
        handle = EntityHandle(name or self._next_name("rigid_asset"))
        self._asset_specs.append(
            (
                handle,
                ShapeMatchingAssetSpec(
                    path=path,
                    sampling_mode=sampling_mode,
                    spacing=spacing,
                    particle_mass=particle_mass,
                    particle_radius=particle_radius,
                    phase=phase,
                    motion=motion,
                    transform=transform or AssetTransform(),
                    shape_matching_stiffness=shape_matching_stiffness,
                ),
            )
        )
        return handle

    def add_deformable_asset(
        self,
        *,
        path: str,
        sampling_mode: str = "solid",
        spacing: float,
        particle_mass: float,
        particle_radius: float,
        phase: int = 2,
        motion: str = "dynamic",
        transform: AssetTransform | None = None,
        shape_matching_stiffness: float = 0.75,
        name: str | None = None,
    ) -> EntityHandle:
        self._require_unbuilt()
        handle = EntityHandle(name or self._next_name("deformable_asset"))
        self._asset_specs.append(
            (
                handle,
                ShapeMatchingAssetSpec(
                    path=path,
                    sampling_mode=sampling_mode,
                    spacing=spacing,
                    particle_mass=particle_mass,
                    particle_radius=particle_radius,
                    phase=phase,
                    motion=motion,
                    transform=transform or AssetTransform(),
                    shape_matching_stiffness=shape_matching_stiffness,
                ),
            )
        )
        return handle

    def add_particle_pair_contact(
        self,
        *,
        phase_a: int,
        phase_b: int,
        radius_a: float,
        radius_b: float,
        compliance: float = 0.0,
        damping_beta: float = 0.0,
        ignore_same_body: bool = True,
    ) -> None:
        self._require_unbuilt()
        self._particle_pair_contact_specs.append(
            ParticlePairContactSpec(
                phase_a=phase_a,
                phase_b=phase_b,
                radius_a=radius_a,
                radius_b=radius_b,
                compliance=compliance,
                damping_beta=damping_beta,
                ignore_same_body=ignore_same_body,
            )
        )

    def add_static_box_collider(
        self,
        *,
        min_corner: Vec3,
        max_corner: Vec3,
        particle_radius: float,
        compliance: float = 0.0,
        damping_beta: float = 0.0,
        name: str | None = None,
    ) -> ColliderHandle:
        self._require_unbuilt()
        handle = ColliderHandle(name or self._next_collider_name("static_box"))
        self._static_colliders.append(
            (
                handle,
                StaticBoxColliderSpec(
                    min_corner=min_corner,
                    max_corner=max_corner,
                    particle_radius=particle_radius,
                    compliance=compliance,
                    damping_beta=damping_beta,
                ),
            )
        )
        return handle

    def add_kinematic_box_collider(
        self,
        *,
        min_corner: Vec3,
        max_corner: Vec3,
        particle_radius: float,
        compliance: float = 0.0,
        damping_beta: float = 0.0,
        linear_velocity: Vec3 = (0.0, 0.0, 0.0),
        name: str | None = None,
    ) -> ColliderHandle:
        self._require_unbuilt()
        handle = ColliderHandle(name or self._next_collider_name("kinematic_box"))
        self._kinematic_colliders.append(
            (
                handle,
                KinematicBoxColliderSpec(
                    min_corner=min_corner,
                    max_corner=max_corner,
                    particle_radius=particle_radius,
                    compliance=compliance,
                    damping_beta=damping_beta,
                    linear_velocity=linear_velocity,
                ),
            )
        )
        return handle

    def add_distance_constraints(self, spec: DistanceConstraintSpec) -> None:
        self._require_unbuilt()
        self._distance_specs.append(spec)

    def build(self) -> None:
        self._require_unbuilt()
        self._validate_specs()

        (
            positions,
            inv_masses,
            phases,
            body_ids,
            fluid_ranges,
            generated_distance_specs,
            generated_shape_specs,
            generated_kinematic_assets,
        ) = self._build_particle_arrays()
        self.state = self._upload_state(positions, inv_masses, phases, body_ids)

        distance_constraints = self._build_distance_constraints(
            self.state,
            generated_distance_specs,
        )
        shape_matching_constraints = self._build_shape_matching_constraints(
            self.state,
            generated_shape_specs,
            positions,
        )
        box_colliders, controllers = self._build_box_colliders()
        post_predict_controllers = self._build_kinematic_asset_controllers(
            self.state,
            generated_kinematic_assets,
        )
        contacts = self._build_contacts(self.state, len(box_colliders))
        contact_generator = None
        if contacts is not None:
            contact_generator = BoxContactGenerator(self.state, contacts)

        grid = None
        density = None
        fluid_params = None
        pair_contacts = None
        pair_contact_generator = None
        if self._fluid_specs or self._particle_pair_contact_specs:
            grid = SpatialHash3D(
                state=self.state,
                grid_shape=self.config.grid_shape,
                max_particles_per_cell=self.config.max_particles_per_cell,
                max_neighbors_per_particle=self.config.max_neighbors_per_particle,
            )
        if self._fluid_specs:
            density = FluidDensityConstraints(self.state, grid)
            fluid_params = self._build_fluid_params(grid, density, fluid_ranges)
        if self._particle_pair_contact_specs:
            if grid is None:
                raise RuntimeError("particle-pair contacts require a spatial hash")
            pair_contacts = ParticlePairContactConstraints(
                max_contacts=self.config.max_particle_pair_contacts,
                state=self.state,
            )
            pair_contact_generator = ParticlePairContactGenerator(
                self.state,
                grid,
                pair_contacts,
            )

        self.simulation = XPBDSimulation(
            state=self.state,
            config=self.config.solver,
            distance_constraints=distance_constraints,
            shape_matching_constraints=shape_matching_constraints,
            grid=grid,
            density=density,
            fluid_params=fluid_params,
            contacts=contacts,
            contact_generator=contact_generator,
            pair_contacts=pair_contacts,
            pair_contact_generator=pair_contact_generator,
            particle_pair_contact_specs=tuple(self._particle_pair_contact_specs),
            box_colliders=tuple(box_colliders),
            controllers=tuple(controllers),
            post_predict_controllers=tuple(post_predict_controllers),
            grid_origin=self.config.grid_origin,
            neighbor_search_radius=self._neighbor_search_radius(),
        )
        self._built = True

    def step(self) -> None:
        self._require_built()
        assert self.simulation is not None
        self.simulation.step()

    def compute_densities(self) -> None:
        self._require_built()
        assert self.simulation is not None
        self.simulation.compute_densities()

    def particle_count(self) -> int:
        self._require_built()
        assert self.state is not None
        return self.state.count()

    def entity_range(self, handle: EntityHandle) -> ParticleRange:
        self._require_built()
        if handle.range is None:
            raise RuntimeError("entity handle has no particle range")
        return handle.range

    def density_error_stats(self) -> dict[str, float]:
        self._require_built()
        assert self.simulation is not None
        if self.simulation.density is None or self.simulation.fluid_params is None:
            return {
                "avg_density": 0.0,
                "avg_density_error": 0.0,
                "max_density_error": 0.0,
                "avg_density_violation": 0.0,
                "max_density_violation": 0.0,
            }

        self.compute_densities()
        density_values = self.simulation.density.density.to_numpy()
        rest_density = self.simulation.fluid_params.rest_density
        fluid_density_values = np.concatenate(
            [
                density_values[particle_range.start : particle_range.stop]
                for particle_range in self.simulation.fluid_params.particle_ranges
            ]
        )
        ratio_error = fluid_density_values / rest_density - 1.0
        abs_error = np.abs(ratio_error)
        violations = np.clip(ratio_error, a_min=0.0, a_max=None)
        return {
            "avg_density": float(fluid_density_values.mean()),
            "avg_density_error": float(abs_error.mean()),
            "max_density_error": float(abs_error.max()),
            "avg_density_violation": float(violations.mean()),
            "max_density_violation": float(violations.max()),
        }

    def contact_stats(self) -> dict[str, int]:
        self._require_built()
        assert self.simulation is not None
        return {
            "current_contacts": self.simulation.current_contacts,
            "max_contacts_seen": self.simulation.max_contacts_seen,
            "contact_overflows": self.simulation.max_contact_overflows,
        }

    def particle_pair_contact_stats(self) -> dict[str, int | float]:
        self._require_built()
        assert self.simulation is not None
        return {
            "current_pair_contacts": self.simulation.current_pair_contacts,
            "max_pair_contacts_seen": self.simulation.max_pair_contacts_seen,
            "pair_contact_overflows": self.simulation.max_pair_contact_overflows,
            "max_pair_contact_violation": self.simulation.max_pair_contact_violation,
        }

    def distance_constraint_count(self) -> int:
        self._require_built()
        assert self.simulation is not None
        if self.simulation.distance_constraints is None:
            return 0
        return self.simulation.distance_constraints.count()

    def shape_matching_constraint_count(self) -> int:
        self._require_built()
        assert self.simulation is not None
        if self.simulation.shape_matching_constraints is None:
            return 0
        return self.simulation.shape_matching_constraints.count()

    def spatial_hash_stats(self) -> dict[str, int]:
        self._require_built()
        assert self.simulation is not None
        return {
            "cell_overflows": self.simulation.cell_overflows(),
            "neighbor_overflows": self.simulation.neighbor_overflows(),
        }

    def collider_state(self, handle: ColliderHandle) -> BoxColliderState:
        self._require_built()
        assert self.simulation is not None
        if handle.index is None:
            raise RuntimeError("collider handle has no runtime index")
        return self.simulation.box_colliders[handle.index]

    def _build_particle_arrays(
        self,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        tuple[ParticleRange, ...],
        tuple[DistanceConstraintSpec, ...],
        tuple[ShapeMatchingConstraintSpec, ...],
        tuple[tuple[ParticleRange, np.ndarray, AssetTransform], ...],
    ]:
        position_chunks: list[np.ndarray] = []
        inv_mass_chunks: list[np.ndarray] = []
        phase_chunks: list[np.ndarray] = []
        body_id_chunks: list[np.ndarray] = []
        fluid_ranges: list[ParticleRange] = []
        generated_distance_specs: list[DistanceConstraintSpec] = []
        generated_shape_specs: list[ShapeMatchingConstraintSpec] = []
        generated_kinematic_assets: list[tuple[ParticleRange, np.ndarray, AssetTransform]] = []
        offset = 0
        next_body_id = 0

        for handle, spec in self._particle_specs:
            positions = _lattice_positions(spec.shape, spec.origin, spec.spacing)
            count = len(positions)
            inv_masses = np.full(count, 1.0 / spec.particle_mass, dtype=np.float32)
            phases = np.full(count, spec.phase, dtype=np.int32)
            body_ids = np.full(count, -1, dtype=np.int32)
            handle.range = ParticleRange(offset, count)
            offset += count
            position_chunks.append(positions)
            inv_mass_chunks.append(inv_masses)
            phase_chunks.append(phases)
            body_id_chunks.append(body_ids)

        for handle, spec in self._elastic_box_specs:
            positions, inv_masses, distance_spec = _elastic_box_particles_and_constraints(
                spec,
                offset,
            )
            count = len(positions)
            phases = np.full(count, spec.phase, dtype=np.int32)
            body_ids = np.full(count, -1, dtype=np.int32)
            handle.range = ParticleRange(offset, count)
            offset += count
            position_chunks.append(positions)
            inv_mass_chunks.append(inv_masses)
            phase_chunks.append(phases)
            body_id_chunks.append(body_ids)
            generated_distance_specs.append(distance_spec)

        for handle, spec in self._asset_specs:
            samples = sample_mesh_particles(
                spec.path,
                sampling_mode=spec.sampling_mode,
                spacing=spec.spacing,
                transform=spec.transform,
            )
            count = samples.count
            motion = spec.motion.lower()
            inv_mass_value = 0.0 if motion in ("fixed", "kinematic") else 1.0 / spec.particle_mass
            inv_masses = np.full(count, inv_mass_value, dtype=np.float32)
            phases = np.full(count, spec.phase, dtype=np.int32)
            body_ids = np.full(count, next_body_id, dtype=np.int32)
            next_body_id += 1

            particle_range = ParticleRange(offset, count)
            handle.range = particle_range
            offset += count
            position_chunks.append(samples.world_positions)
            inv_mass_chunks.append(inv_masses)
            phase_chunks.append(phases)
            body_id_chunks.append(body_ids)

            if motion == "dynamic" and spec.shape_matching_stiffness > 0.0:
                generated_shape_specs.append(
                    ShapeMatchingConstraintSpec(
                        particle_range=particle_range,
                        stiffness=spec.shape_matching_stiffness,
                    )
                )
            elif motion == "kinematic":
                generated_kinematic_assets.append(
                    (particle_range, samples.local_positions, spec.transform)
                )

        for handle, spec in self._fluid_specs:
            positions = _lattice_positions(spec.shape, spec.origin, spec.spacing)
            count = len(positions)
            inv_masses = np.full(count, 1.0 / spec.particle_mass, dtype=np.float32)
            phases = np.full(count, spec.phase, dtype=np.int32)
            body_ids = np.full(count, -1, dtype=np.int32)
            particle_range = ParticleRange(offset, count)
            handle.range = particle_range
            fluid_ranges.append(particle_range)
            offset += count
            position_chunks.append(positions)
            inv_mass_chunks.append(inv_masses)
            phase_chunks.append(phases)
            body_id_chunks.append(body_ids)

        if not position_chunks:
            raise ValueError("Scene must contain at least one particle entity")

        return (
            np.concatenate(position_chunks).astype(np.float32),
            np.concatenate(inv_mass_chunks).astype(np.float32),
            np.concatenate(phase_chunks).astype(np.int32),
            np.concatenate(body_id_chunks).astype(np.int32),
            tuple(fluid_ranges),
            tuple(generated_distance_specs),
            tuple(generated_shape_specs),
            tuple(generated_kinematic_assets),
        )

    def _upload_state(
        self,
        positions: np.ndarray,
        inv_masses: np.ndarray,
        phases: np.ndarray,
        body_ids: np.ndarray,
    ) -> SimulationState:
        count = int(len(positions))
        state = SimulationState(max_particles=count)
        velocities = np.zeros((count, 3), dtype=np.float32)

        state.particle_count[None] = count
        state.x.from_numpy(positions)
        state.x_prev.from_numpy(positions)
        state.v.from_numpy(velocities)
        state.inv_mass.from_numpy(inv_masses)
        state.phase.from_numpy(phases)
        state.body_id.from_numpy(body_ids)
        return state

    def _build_distance_constraints(
        self,
        state: SimulationState,
        generated_specs: tuple[DistanceConstraintSpec, ...],
    ) -> DistanceConstraints | None:
        all_specs = tuple(self._distance_specs) + generated_specs
        constraint_count = sum(len(spec.particle_i) for spec in all_specs)
        if constraint_count == 0:
            return None

        color_count = _distance_color_count(all_specs)
        constraints = DistanceConstraints(constraint_count, state, color_count=color_count)
        particle_i = np.zeros(constraint_count, dtype=np.int32)
        particle_j = np.zeros(constraint_count, dtype=np.int32)
        rest_lengths = np.zeros(constraint_count, dtype=np.float32)
        compliances = np.zeros(constraint_count, dtype=np.float32)
        damping_betas = np.zeros(constraint_count, dtype=np.float32)
        colors = np.zeros(constraint_count, dtype=np.int32)

        offset = 0
        for spec in all_specs:
            count = len(spec.particle_i)
            if len(spec.particle_j) != count:
                raise ValueError("distance particle_j length must match particle_i")
            if len(spec.rest_lengths) != count or len(spec.compliances) != count:
                raise ValueError("distance scalar arrays must match particle_i")
            if spec.damping_betas is not None and len(spec.damping_betas) != count:
                raise ValueError("distance damping_betas length must match particle_i")
            particle_i[offset : offset + count] = np.asarray(spec.particle_i, dtype=np.int32)
            particle_j[offset : offset + count] = np.asarray(spec.particle_j, dtype=np.int32)
            rest_lengths[offset : offset + count] = np.asarray(
                spec.rest_lengths,
                dtype=np.float32,
            )
            compliances[offset : offset + count] = np.asarray(
                spec.compliances,
                dtype=np.float32,
            )
            if spec.damping_betas is not None:
                damping_betas[offset : offset + count] = np.asarray(
                    spec.damping_betas,
                    dtype=np.float32,
                )
            if spec.colors is None:
                colors[offset : offset + count] = (
                    np.arange(count, dtype=np.int32) % constraints.color_count
                )
            else:
                if len(spec.colors) != count:
                    raise ValueError("distance colors length must match particle_i")
                colors[offset : offset + count] = np.asarray(spec.colors, dtype=np.int32)
            offset += count

        constraints.constraint_count[None] = constraint_count
        constraints.particle_i.from_numpy(particle_i)
        constraints.particle_j.from_numpy(particle_j)
        constraints.rest_length.from_numpy(rest_lengths)
        constraints.compliance.from_numpy(compliances)
        constraints.damping_beta.from_numpy(damping_betas)
        constraints.color.from_numpy(colors)
        constraints.lambda_accum.from_numpy(np.zeros(constraint_count, dtype=np.float32))
        return constraints

    def _build_shape_matching_constraints(
        self,
        state: SimulationState,
        generated_specs: tuple[ShapeMatchingConstraintSpec, ...],
        rest_positions: np.ndarray,
    ) -> ShapeMatchingConstraints | None:
        if len(generated_specs) == 0:
            return None

        max_particles_per_group = max(spec.particle_range.count for spec in generated_specs)
        constraints = ShapeMatchingConstraints(
            max_groups=len(generated_specs),
            max_particles_per_group=max_particles_per_group,
            state=state,
        )
        starts = np.zeros(len(generated_specs), dtype=np.int32)
        counts = np.zeros(len(generated_specs), dtype=np.int32)
        stiffness = np.zeros(len(generated_specs), dtype=np.float32)
        rest_local = np.zeros((state.max_particles, 3), dtype=np.float32)

        for group_index, spec in enumerate(generated_specs):
            particle_range = spec.particle_range
            start = particle_range.start
            stop = particle_range.stop
            group_positions = rest_positions[start:stop]
            center = group_positions.mean(axis=0)
            rest_local[start:stop] = group_positions - center[None, :]
            starts[group_index] = start
            counts[group_index] = particle_range.count
            stiffness[group_index] = spec.stiffness

        constraints.group_count[None] = len(generated_specs)
        constraints.group_start.from_numpy(starts)
        constraints.group_particle_count.from_numpy(counts)
        constraints.stiffness.from_numpy(stiffness)
        constraints.rest_local.from_numpy(rest_local)
        return constraints

    def _build_kinematic_asset_controllers(
        self,
        state: SimulationState,
        generated_assets: tuple[tuple[ParticleRange, np.ndarray, AssetTransform], ...],
    ) -> list[SceneController]:
        controllers: list[SceneController] = []
        for particle_range, local_positions, transform in generated_assets:
            controllers.append(
                KinematicAssetController(
                    state=state,
                    particle_range=particle_range,
                    local_positions=local_positions,
                    transform=transform,
                )
            )
        return controllers

    def _build_contacts(
        self,
        state: SimulationState,
        collider_count: int,
    ) -> ContactConstraints | None:
        if collider_count == 0:
            return None
        return ContactConstraints(
            max_contacts=state.max_particles * collider_count,
            state=state,
        )

    def _build_box_colliders(
        self,
    ) -> tuple[list[BoxColliderState], list[SceneController]]:
        colliders: list[BoxColliderState] = []
        controllers: list[SceneController] = []

        for handle, spec in self._static_colliders:
            handle.index = len(colliders)
            colliders.append(
                BoxColliderState(
                    spec.min_corner,
                    spec.max_corner,
                    spec.particle_radius,
                    spec.compliance,
                    spec.damping_beta,
                )
            )

        for handle, spec in self._kinematic_colliders:
            handle.index = len(colliders)
            collider = BoxColliderState(
                spec.min_corner,
                spec.max_corner,
                spec.particle_radius,
                spec.compliance,
                spec.damping_beta,
                KinematicTransform(linear_velocity=spec.linear_velocity),
            )
            colliders.append(collider)
            controllers.append(LinearKinematicBoxController(collider))

        return colliders, controllers

    def _build_fluid_params(
        self,
        grid: SpatialHash3D,
        density: FluidDensityConstraints,
        fluid_ranges: tuple[ParticleRange, ...],
    ) -> FluidParams:
        first = self._fluid_specs[0][1]
        rest_density = (
            float(first.rest_density)
            if first.rest_density is not None
            else _reference_fluid_rest_density(first)
        )
        solid_phase = -1
        solid_particle_mass = 0.0
        solid_density_scale = 0.0
        if self._fluid_density_support_specs:
            support = self._fluid_density_support_specs[0]
            solid_phase = support.phase
            solid_particle_mass = support.particle_mass
            solid_density_scale = support.sampling_scale
        return FluidParams(
            particle_mass=first.particle_mass,
            kernel_radius=first.kernel_radius,
            density_compliance=first.density_compliance,
            density_sor=first.density_sor,
            density_damping_beta=first.density_damping_beta,
            artificial_pressure_k=first.artificial_pressure_k,
            artificial_pressure_delta_q=first.artificial_pressure_delta_q,
            phase=first.phase,
            rest_density=rest_density,
            particle_ranges=fluid_ranges,
            solid_phase=solid_phase,
            solid_particle_mass=solid_particle_mass,
            solid_density_scale=solid_density_scale,
        )

    def _neighbor_search_radius(self) -> float:
        radius = 0.0
        if self._fluid_specs:
            radius = max(radius, self._fluid_specs[0][1].kernel_radius)
        for spec in self._particle_pair_contact_specs:
            radius = max(radius, spec.radius_a + spec.radius_b)
        return radius

    def _validate_specs(self) -> None:
        solver = self.config.solver
        if solver.dt <= 0.0:
            raise ValueError("solver dt must be positive")
        if solver.substeps < 1:
            raise ValueError("solver substeps must be at least 1")
        if solver.iterations < 1:
            raise ValueError("solver iterations must be at least 1")
        if self.config.max_particles_per_cell < 1:
            raise ValueError("max_particles_per_cell must be positive")
        if self.config.max_neighbors_per_particle < 1:
            raise ValueError("max_neighbors_per_particle must be positive")
        if self.config.max_particle_pair_contacts < 1:
            raise ValueError("max_particle_pair_contacts must be positive")
        if any(axis < 1 for axis in self.config.grid_shape):
            raise ValueError("grid_shape dimensions must be positive")
        for _, spec in self._particle_specs:
            _validate_lattice(spec.shape, spec.spacing, spec.particle_mass)
        for _, spec in self._elastic_box_specs:
            _validate_elastic_box(spec)
        for _, spec in self._asset_specs:
            _validate_asset(spec)
        for _, spec in self._fluid_specs:
            _validate_lattice(spec.shape, spec.spacing, spec.particle_mass)
            if spec.particle_radius <= 0.0:
                raise ValueError("fluid particle_radius must be positive")
            if spec.kernel_radius <= 0.0:
                raise ValueError("fluid kernel_radius must be positive")
            if spec.density_compliance < 0.0:
                raise ValueError("fluid density_compliance must be non-negative")
            if spec.rest_density is not None and spec.rest_density <= 0.0:
                raise ValueError("fluid rest_density must be positive when provided")
            if spec.density_sor <= 0.0:
                raise ValueError("fluid density_sor must be positive")
            if spec.density_damping_beta < 0.0:
                raise ValueError("fluid density_damping_beta must be non-negative")
            if spec.artificial_pressure_k < 0.0:
                raise ValueError("fluid artificial_pressure_k must be non-negative")
            if spec.artificial_pressure_delta_q <= 0.0:
                raise ValueError("fluid artificial_pressure_delta_q must be positive")
        if len(self._fluid_specs) > 1:
            first = self._fluid_specs[0][1]
            for _, spec in self._fluid_specs[1:]:
                if spec.particle_mass != first.particle_mass:
                    raise ValueError("fluid blocks must share particle_mass in v1")
                if spec.kernel_radius != first.kernel_radius:
                    raise ValueError("fluid blocks must share kernel_radius in v1")
                if spec.density_compliance != first.density_compliance:
                    raise ValueError("fluid blocks must share density_compliance in v1")
                if spec.rest_density != first.rest_density:
                    raise ValueError("fluid blocks must share rest_density in v1")
                if spec.density_sor != first.density_sor:
                    raise ValueError("fluid blocks must share density_sor in v1")
                if spec.density_damping_beta != first.density_damping_beta:
                    raise ValueError("fluid blocks must share density_damping_beta in v1")
                if spec.artificial_pressure_k != first.artificial_pressure_k:
                    raise ValueError("fluid blocks must share artificial_pressure_k in v1")
                if spec.artificial_pressure_delta_q != first.artificial_pressure_delta_q:
                    raise ValueError("fluid blocks must share artificial_pressure_delta_q in v1")
                if spec.phase != first.phase:
                    raise ValueError("fluid blocks must share phase in v1")
        for _, collider in self._static_colliders:
            _validate_box_collider(
                collider.min_corner,
                collider.max_corner,
                collider.particle_radius,
                collider.compliance,
                collider.damping_beta,
            )
        for _, collider in self._kinematic_colliders:
            _validate_box_collider(
                collider.min_corner,
                collider.max_corner,
                collider.particle_radius,
                collider.compliance,
                collider.damping_beta,
            )
            _validate_vec3(collider.linear_velocity, "linear_velocity")
        for spec in self._particle_pair_contact_specs:
            if spec.radius_a <= 0.0 or spec.radius_b <= 0.0:
                raise ValueError("particle-pair contact radii must be positive")
            if spec.compliance < 0.0:
                raise ValueError("particle-pair contact compliance must be non-negative")
            if spec.damping_beta < 0.0:
                raise ValueError("particle-pair contact damping_beta must be non-negative")
        if len(self._fluid_density_support_specs) > 1:
            raise ValueError("only one fluid density support phase is supported in v1")
        for spec in self._fluid_density_support_specs:
            if spec.particle_mass <= 0.0:
                raise ValueError("fluid density support particle_mass must be positive")
            if spec.sampling_scale < 0.0:
                raise ValueError("fluid density support sampling_scale must be non-negative")

    def _next_name(self, prefix: str) -> str:
        return (
            f"{prefix}_"
            f"{len(self._particle_specs) + len(self._elastic_box_specs) + len(self._asset_specs) + len(self._fluid_specs)}"
        )

    def _next_collider_name(self, prefix: str) -> str:
        return f"{prefix}_{len(self._static_colliders) + len(self._kinematic_colliders)}"

    def _require_unbuilt(self) -> None:
        if self._built:
            raise RuntimeError("Scene has already been built")

    def _require_built(self) -> None:
        if not self._built:
            raise RuntimeError("Scene.build() must be called first")


def _validate_box_collider(
    min_corner: Vec3,
    max_corner: Vec3,
    particle_radius: float,
    compliance: float,
    damping_beta: float,
) -> None:
    _validate_vec3(min_corner, "min_corner")
    _validate_vec3(max_corner, "max_corner")
    if particle_radius <= 0.0:
        raise ValueError("box collider particle_radius must be positive")
    if compliance < 0.0:
        raise ValueError("box collider compliance must be non-negative")
    if damping_beta < 0.0:
        raise ValueError("box collider damping_beta must be non-negative")
    if any(min_corner[i] >= max_corner[i] for i in range(3)):
        raise ValueError("box collider min_corner must be below max_corner")


def _validate_asset(spec: ShapeMatchingAssetSpec) -> None:
    if not Path(spec.path).exists():
        raise ValueError(f"asset path does not exist: {spec.path}")
    if spec.sampling_mode.lower() not in ("solid", "surface"):
        raise ValueError("asset sampling_mode must be 'solid' or 'surface'")
    if spec.motion.lower() not in ("dynamic", "fixed", "kinematic"):
        raise ValueError("asset motion must be 'dynamic', 'fixed', or 'kinematic'")
    if spec.spacing <= 0.0:
        raise ValueError("asset spacing must be positive")
    if spec.particle_mass <= 0.0:
        raise ValueError("asset particle_mass must be positive")
    if spec.particle_radius <= 0.0:
        raise ValueError("asset particle_radius must be positive")
    if spec.shape_matching_stiffness < 0.0 or spec.shape_matching_stiffness > 1.0:
        raise ValueError("asset shape_matching_stiffness must be between 0 and 1")
    _validate_asset_transform(spec.transform)


def _validate_asset_transform(transform: AssetTransform) -> None:
    _validate_vec3(transform.translation, "asset translation")
    _validate_vec3(transform.rotation_euler, "asset rotation_euler")
    _validate_vec3(transform.linear_velocity, "asset linear_velocity")
    _validate_vec3(transform.angular_velocity, "asset angular_velocity")
    if isinstance(transform.scale, tuple):
        _validate_vec3(transform.scale, "asset scale")
        if any(component <= 0.0 for component in transform.scale):
            raise ValueError("asset scale must be positive")
    else:
        if not np.isfinite(transform.scale):
            raise ValueError("asset scale must be finite")
        if transform.scale <= 0.0:
            raise ValueError("asset scale must be positive")


def _validate_elastic_box(spec: ElasticBoxSpec) -> None:
    _validate_vec3(spec.min_corner, "elastic min_corner")
    _validate_vec3(spec.max_corner, "elastic max_corner")
    if any(spec.min_corner[i] >= spec.max_corner[i] for i in range(3)):
        raise ValueError("elastic box min_corner must be below max_corner")
    if spec.spacing <= 0.0:
        raise ValueError("elastic box spacing must be positive")
    if spec.particle_mass <= 0.0:
        raise ValueError("elastic box particle_mass must be positive")
    if spec.stretch_compliance < 0.0:
        raise ValueError("elastic box stretch_compliance must be non-negative")
    if spec.bend_compliance < 0.0:
        raise ValueError("elastic box bend_compliance must be non-negative")
    if spec.stretch_damping_beta < 0.0:
        raise ValueError("elastic box stretch_damping_beta must be non-negative")
    if spec.bend_damping_beta < 0.0:
        raise ValueError("elastic box bend_damping_beta must be non-negative")
    if any(_axis_count(spec.min_corner[i], spec.max_corner[i], spec.spacing) < 2 for i in range(3)):
        raise ValueError("elastic box needs at least two samples on each axis")


def _elastic_box_particles_and_constraints(
    spec: ElasticBoxSpec,
    global_offset: int,
) -> tuple[np.ndarray, np.ndarray, DistanceConstraintSpec]:
    axis_counts = tuple(
        _axis_count(spec.min_corner[axis], spec.max_corner[axis], spec.spacing)
        for axis in range(3)
    )
    nx, ny, nz = axis_counts
    dx = _axis_step(spec.min_corner[0], spec.max_corner[0], nx)
    dy = _axis_step(spec.min_corner[1], spec.max_corner[1], ny)
    dz = _axis_step(spec.min_corner[2], spec.max_corner[2], nz)

    local_index: dict[tuple[int, int, int], int] = {}
    position_list: list[tuple[float, float, float]] = []
    inv_mass_list: list[float] = []

    for iz in range(nz):
        for iy in range(ny):
            for ix in range(nx):
                if _is_open_box_shell_point(ix, iy, iz, nx, nz):
                    local_index[(ix, iy, iz)] = len(position_list)
                    position_list.append(
                        (
                            spec.min_corner[0] + dx * ix,
                            spec.min_corner[1] + dy * iy,
                            spec.min_corner[2] + dz * iz,
                        )
                    )
                    fixed = spec.fix_bottom and iy == 0
                    inv_mass_list.append(0.0 if fixed else 1.0 / spec.particle_mass)

    positions = np.asarray(position_list, dtype=np.float32)
    inv_masses = np.asarray(inv_mass_list, dtype=np.float32)

    edge_params: dict[tuple[int, int], tuple[float, float]] = {}

    def add_grid_edge(
        a: tuple[int, int, int],
        b: tuple[int, int, int],
        compliance: float,
        damping_beta: float,
    ) -> None:
        if a in local_index and b in local_index:
            _add_unique_edge(
                edge_params,
                local_index[a],
                local_index[b],
                compliance,
                damping_beta,
            )

    for iz in range(nz):
        for iy in range(ny):
            for ix in range(nx):
                a = (ix, iy, iz)
                if a in local_index:
                    add_grid_edge(
                        a,
                        (ix + 1, iy, iz),
                        spec.stretch_compliance,
                        spec.stretch_damping_beta,
                    )
                    add_grid_edge(
                        a,
                        (ix, iy + 1, iz),
                        spec.stretch_compliance,
                        spec.stretch_damping_beta,
                    )
                    add_grid_edge(
                        a,
                        (ix, iy, iz + 1),
                        spec.stretch_compliance,
                        spec.stretch_damping_beta,
                    )

                    # Two-step distance constraints are a lightweight bending
                    # approximation for this particle shell. They use the same
                    # XPBD distance update with a usually softer compliance.
                    add_grid_edge(
                        a,
                        (ix + 2, iy, iz),
                        spec.bend_compliance,
                        spec.bend_damping_beta,
                    )
                    add_grid_edge(
                        a,
                        (ix, iy + 2, iz),
                        spec.bend_compliance,
                        spec.bend_damping_beta,
                    )
                    add_grid_edge(
                        a,
                        (ix, iy, iz + 2),
                        spec.bend_compliance,
                        spec.bend_damping_beta,
                    )

    _add_surface_diagonals(
        edge_params,
        local_index,
        nx,
        ny,
        nz,
        spec.stretch_compliance,
        spec.stretch_damping_beta,
    )

    particle_i: list[int] = []
    particle_j: list[int] = []
    rest_lengths: list[float] = []
    compliances: list[float] = []
    damping_betas: list[float] = []

    for (local_i, local_j), (compliance, damping_beta) in edge_params.items():
        particle_i.append(global_offset + local_i)
        particle_j.append(global_offset + local_j)
        delta = positions[local_i] - positions[local_j]
        rest_lengths.append(float(np.sqrt(np.dot(delta, delta))))
        compliances.append(compliance)
        damping_betas.append(damping_beta)

    colors = _color_edges_greedy(particle_i, particle_j)
    return (
        positions,
        inv_masses,
        DistanceConstraintSpec(
            particle_i=particle_i,
            particle_j=particle_j,
            rest_lengths=rest_lengths,
            compliances=compliances,
            damping_betas=damping_betas,
            colors=colors,
        ),
    )


def _add_surface_diagonals(
    edge_params: dict[tuple[int, int], tuple[float, float]],
    local_index: dict[tuple[int, int, int], int],
    nx: int,
    ny: int,
    nz: int,
    compliance: float,
    damping_beta: float,
) -> None:
    for ix in range(nx - 1):
        for iz in range(nz - 1):
            _add_quad_diagonals(edge_params, local_index, (ix, 0, iz), (1, 0, 0), (0, 0, 1), compliance, damping_beta)

    for iy in range(ny - 1):
        for iz in range(nz - 1):
            _add_quad_diagonals(edge_params, local_index, (0, iy, iz), (0, 1, 0), (0, 0, 1), compliance, damping_beta)
            _add_quad_diagonals(edge_params, local_index, (nx - 1, iy, iz), (0, 1, 0), (0, 0, 1), compliance, damping_beta)

    for ix in range(nx - 1):
        for iy in range(ny - 1):
            _add_quad_diagonals(edge_params, local_index, (ix, iy, 0), (1, 0, 0), (0, 1, 0), compliance, damping_beta)
            _add_quad_diagonals(edge_params, local_index, (ix, iy, nz - 1), (1, 0, 0), (0, 1, 0), compliance, damping_beta)


def _add_quad_diagonals(
    edge_params: dict[tuple[int, int], tuple[float, float]],
    local_index: dict[tuple[int, int, int], int],
    base: tuple[int, int, int],
    axis_a: tuple[int, int, int],
    axis_b: tuple[int, int, int],
    compliance: float,
    damping_beta: float,
) -> None:
    p00 = base
    p10 = _add_coord(base, axis_a)
    p01 = _add_coord(base, axis_b)
    p11 = _add_coord(p10, axis_b)
    if p00 in local_index and p10 in local_index and p01 in local_index and p11 in local_index:
        _add_unique_edge(edge_params, local_index[p00], local_index[p11], compliance, damping_beta)
        _add_unique_edge(edge_params, local_index[p10], local_index[p01], compliance, damping_beta)


def _add_coord(
    a: tuple[int, int, int],
    b: tuple[int, int, int],
) -> tuple[int, int, int]:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _add_unique_edge(
    edges: dict[tuple[int, int], tuple[float, float]],
    local_i: int,
    local_j: int,
    compliance: float,
    damping_beta: float,
) -> None:
    if local_i == local_j:
        return
    key = (local_i, local_j) if local_i < local_j else (local_j, local_i)
    if key in edges:
        current_compliance, current_damping_beta = edges[key]
        if compliance < current_compliance:
            edges[key] = (compliance, damping_beta)
        elif compliance == current_compliance:
            edges[key] = (current_compliance, max(current_damping_beta, damping_beta))
    else:
        edges[key] = (compliance, damping_beta)


def _color_edges_greedy(
    particle_i: list[int],
    particle_j: list[int],
) -> list[int]:
    incident_colors: dict[int, set[int]] = {}
    colors: list[int] = []
    for i, j in zip(particle_i, particle_j):
        used = incident_colors.get(i, set()) | incident_colors.get(j, set())
        color = 0
        while color in used:
            color += 1
        colors.append(color)
        incident_colors.setdefault(i, set()).add(color)
        incident_colors.setdefault(j, set()).add(color)
    return colors


def _distance_color_count(specs: tuple[DistanceConstraintSpec, ...]) -> int:
    color_count = 2
    for spec in specs:
        if spec.colors is not None and len(spec.colors) > 0:
            color_count = max(color_count, max(spec.colors) + 1)
    return color_count


def _axis_count(min_value: float, max_value: float, spacing: float) -> int:
    return int(round((max_value - min_value) / spacing)) + 1


def _axis_step(min_value: float, max_value: float, count: int) -> float:
    if count <= 1:
        return 0.0
    return (max_value - min_value) / float(count - 1)


def _is_open_box_shell_point(ix: int, iy: int, iz: int, nx: int, nz: int) -> bool:
    return iy == 0 or ix == 0 or ix == nx - 1 or iz == 0 or iz == nz - 1


def _reference_fluid_rest_density(spec: FluidBlockSpec) -> float:
    """Estimate rho0 from a filled regular lattice, not a free-surface block."""

    extent = int(np.ceil(spec.kernel_radius / spec.spacing))
    rho = 0.0
    for iz in range(-extent, extent + 1):
        for iy in range(-extent, extent + 1):
            for ix in range(-extent, extent + 1):
                r2 = spec.spacing * spec.spacing * float(ix * ix + iy * iy + iz * iz)
                rho += spec.particle_mass * _poly6_reference(r2, spec.kernel_radius)
    if rho <= 0.0:
        raise ValueError("reference fluid rest density must be positive")
    return float(rho)


def _poly6_reference(r2: float, h: float) -> float:
    h2 = h * h
    if r2 >= h2:
        return 0.0
    x = h2 - r2
    h3 = h * h * h
    h9 = h3 * h3 * h3
    return 1.566681471060845 * x * x * x / h9


def _validate_vec3(value: Vec3, name: str) -> None:
    if len(value) != 3:
        raise ValueError(f"{name} must have three components")
    for component in value:
        if not np.isfinite(component):
            raise ValueError(f"{name} must contain finite values")


def _lattice_positions(
    shape: tuple[int, int, int],
    origin: Vec3,
    spacing: float,
) -> np.ndarray:
    nx, ny, nz = shape
    positions = np.zeros((nx * ny * nz, 3), dtype=np.float32)
    index = 0
    for iz in range(nz):
        for iy in range(ny):
            for ix in range(nx):
                positions[index] = (
                    origin[0] + spacing * ix,
                    origin[1] + spacing * iy,
                    origin[2] + spacing * iz,
                )
                index += 1
    return positions


def _validate_lattice(
    shape: tuple[int, int, int],
    spacing: float,
    particle_mass: float,
) -> None:
    if any(axis < 1 for axis in shape):
        raise ValueError("lattice shape dimensions must be positive")
    if spacing <= 0.0:
        raise ValueError("lattice spacing must be positive")
    if particle_mass <= 0.0:
        raise ValueError("particle_mass must be positive")
