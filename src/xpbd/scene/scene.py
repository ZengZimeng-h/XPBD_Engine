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
from xpbd.constraints.tetra_strain import TetrahedralStrainConstraints
from xpbd.constraints.triangle_strain import TriangleStrainConstraints
from xpbd.core.config import SolverConfig
from xpbd.core.state import SimulationState
from xpbd.geometry.mesh_sampling import sample_mesh_particles
from xpbd.geometry.tetrahedral_shell import tetrahedralize_mesh_surface_shell
from xpbd.geometry.transforms import rotation_matrix_xyz
from xpbd.geometry.triangular_shell import triangular_shell_from_mesh
from xpbd.scene.controllers import (
    KinematicAssetController,
    LinearKinematicBoxController,
    SceneController,
    SoftBodyFrameController,
)
from xpbd.scene.simulation import XPBDSimulation
from xpbd.scene.specs import (
    AssetTransform,
    BoxColliderState,
    CantileverBeamSpec,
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
    TetrahedralCantileverBeamSpec,
    TetrahedralFemCup3DSpec,
    TetrahedralShellAssetSpec,
    TetrahedralStrainConstraintSpec,
    TriangularShellAssetSpec,
    TriangularFemCup2DSpec,
    TriangleStrainConstraintSpec,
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
        self._cantilever_beam_specs: list[tuple[EntityHandle, CantileverBeamSpec]] = []
        self._triangular_fem_cup_specs: list[tuple[EntityHandle, TriangularFemCup2DSpec]] = []
        self._tetrahedral_fem_cup_specs: list[tuple[EntityHandle, TetrahedralFemCup3DSpec]] = []
        self._tetrahedral_cantilever_beam_specs: list[
            tuple[EntityHandle, TetrahedralCantileverBeamSpec]
        ] = []
        self._tetrahedral_shell_asset_specs: list[
            tuple[EntityHandle, TetrahedralShellAssetSpec]
        ] = []
        self._triangular_shell_asset_specs: list[
            tuple[EntityHandle, TriangularShellAssetSpec]
        ] = []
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
        density_sor: float = 0.2,
        density_damping_beta: float = 0.0,
        artificial_pressure_k: float = 0.0,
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

    def add_cantilever_beam(
        self,
        *,
        origin: Vec3,
        length: float,
        height: float,
        segments_x: int,
        segments_y: int,
        thickness: float,
        density: float,
        youngs_modulus: float,
        poisson_ratio: float,
        damping_beta: float = 0.0,
        phase: int = 2,
        fix_left: bool = True,
        name: str | None = None,
    ) -> EntityHandle:
        self._require_unbuilt()
        handle = EntityHandle(name or self._next_name("cantilever_beam"))
        spec = CantileverBeamSpec(
            origin=origin,
            length=length,
            height=height,
            segments_x=segments_x,
            segments_y=segments_y,
            thickness=thickness,
            density=density,
            youngs_modulus=youngs_modulus,
            poisson_ratio=poisson_ratio,
            damping_beta=damping_beta,
            phase=phase,
            fix_left=fix_left,
        )
        self._cantilever_beam_specs.append((handle, spec))
        return handle

    def add_triangular_fem_cup_2d(
        self,
        *,
        origin: Vec3,
        width: float,
        height: float,
        wall_thickness: float,
        segments_x: int,
        segments_y: int,
        thickness: float,
        density: float,
        youngs_modulus: float,
        poisson_ratio: float,
        damping_beta: float = 0.0,
        phase: int = 2,
        fix_bottom: bool = True,
        motion: str = "dynamic",
        frame_control: str = "free",
        transform: AssetTransform | None = None,
        name: str | None = None,
    ) -> EntityHandle:
        self._require_unbuilt()
        handle = EntityHandle(name or self._next_name("triangular_fem_cup_2d"))
        spec = TriangularFemCup2DSpec(
            origin=origin,
            width=width,
            height=height,
            wall_thickness=wall_thickness,
            segments_x=segments_x,
            segments_y=segments_y,
            thickness=thickness,
            density=density,
            youngs_modulus=youngs_modulus,
            poisson_ratio=poisson_ratio,
            damping_beta=damping_beta,
            phase=phase,
            fix_bottom=fix_bottom,
            motion=motion,
            frame_control=frame_control,
            transform=transform or AssetTransform(),
        )
        self._triangular_fem_cup_specs.append((handle, spec))
        return handle

    def add_tetrahedral_fem_cup_3d(
        self,
        *,
        origin: Vec3,
        width: float,
        height: float,
        depth: float,
        wall_thickness: float,
        segments_x: int,
        segments_y: int,
        segments_z: int,
        density: float,
        youngs_modulus: float,
        poisson_ratio: float,
        damping_beta: float = 0.0,
        phase: int = 2,
        fix_bottom: bool = True,
        name: str | None = None,
    ) -> EntityHandle:
        self._require_unbuilt()
        handle = EntityHandle(name or self._next_name("tetrahedral_fem_cup_3d"))
        spec = TetrahedralFemCup3DSpec(
            origin=origin,
            width=width,
            height=height,
            depth=depth,
            wall_thickness=wall_thickness,
            segments_x=segments_x,
            segments_y=segments_y,
            segments_z=segments_z,
            density=density,
            youngs_modulus=youngs_modulus,
            poisson_ratio=poisson_ratio,
            damping_beta=damping_beta,
            phase=phase,
            fix_bottom=fix_bottom,
        )
        self._tetrahedral_fem_cup_specs.append((handle, spec))
        return handle

    def add_tetrahedral_cantilever_beam(
        self,
        *,
        origin: Vec3,
        length: float,
        height: float,
        depth: float,
        segments_x: int,
        segments_y: int,
        segments_z: int,
        density: float,
        youngs_modulus: float,
        poisson_ratio: float,
        damping_beta: float = 0.0,
        phase: int = 2,
        fix_left: bool = True,
        name: str | None = None,
    ) -> EntityHandle:
        self._require_unbuilt()
        handle = EntityHandle(name or self._next_name("tetrahedral_cantilever_beam"))
        spec = TetrahedralCantileverBeamSpec(
            origin=origin,
            length=length,
            height=height,
            depth=depth,
            segments_x=segments_x,
            segments_y=segments_y,
            segments_z=segments_z,
            density=density,
            youngs_modulus=youngs_modulus,
            poisson_ratio=poisson_ratio,
            damping_beta=damping_beta,
            phase=phase,
            fix_left=fix_left,
        )
        self._tetrahedral_cantilever_beam_specs.append((handle, spec))
        return handle

    def add_tetrahedral_shell_asset(
        self,
        *,
        path: str,
        voxel_pitch: float,
        density: float,
        youngs_modulus: float,
        poisson_ratio: float,
        damping_beta: float = 0.0,
        phase: int = 2,
        fix_bottom: bool = True,
        transform: AssetTransform | None = None,
        name: str | None = None,
    ) -> EntityHandle:
        self._require_unbuilt()
        handle = EntityHandle(name or self._next_name("tetrahedral_shell_asset"))
        spec = TetrahedralShellAssetSpec(
            path=path,
            voxel_pitch=voxel_pitch,
            density=density,
            youngs_modulus=youngs_modulus,
            poisson_ratio=poisson_ratio,
            damping_beta=damping_beta,
            phase=phase,
            fix_bottom=fix_bottom,
            transform=transform or AssetTransform(),
        )
        self._tetrahedral_shell_asset_specs.append((handle, spec))
        return handle

    def add_triangular_shell_asset(
        self,
        *,
        path: str,
        cluster_pitch: float,
        thickness: float,
        density: float,
        youngs_modulus: float,
        poisson_ratio: float,
        damping_beta: float = 0.0,
        bending_compliance: float = 0.0,
        bending_damping_beta: float = 0.0,
        max_edge_length: float = 0.0,
        phase: int = 2,
        fix_bottom: bool = True,
        motion: str = "dynamic",
        frame_control: str = "free",
        transform: AssetTransform | None = None,
        name: str | None = None,
    ) -> EntityHandle:
        self._require_unbuilt()
        handle = EntityHandle(name or self._next_name("triangular_shell_asset"))
        spec = TriangularShellAssetSpec(
            path=path,
            cluster_pitch=cluster_pitch,
            thickness=thickness,
            density=density,
            youngs_modulus=youngs_modulus,
            poisson_ratio=poisson_ratio,
            damping_beta=damping_beta,
            bending_compliance=bending_compliance,
            bending_damping_beta=bending_damping_beta,
            max_edge_length=max_edge_length,
            phase=phase,
            fix_bottom=fix_bottom,
            motion=motion,
            frame_control=frame_control,
            transform=transform or AssetTransform(),
        )
        self._triangular_shell_asset_specs.append((handle, spec))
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
        participates_in_fluid_density: bool = False,
        frame_control: str = "free",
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
                    participates_in_fluid_density=participates_in_fluid_density,
                    frame_control=frame_control,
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
        participates_in_fluid_density: bool = True,
        frame_control: str = "free",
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
                    participates_in_fluid_density=participates_in_fluid_density,
                    frame_control=frame_control,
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
            density_support_scales,
            fluid_ranges,
            generated_distance_specs,
            generated_triangle_strain_specs,
            generated_tetrahedral_strain_specs,
            generated_shape_specs,
            generated_kinematic_assets,
            generated_frame_assets,
        ) = self._build_particle_arrays()
        self.state = self._upload_state(
            positions,
            inv_masses,
            phases,
            body_ids,
            density_support_scales,
        )

        distance_constraints = self._build_distance_constraints(
            self.state,
            generated_distance_specs,
        )
        triangle_strain_constraints = self._build_triangle_strain_constraints(
            self.state,
            generated_triangle_strain_specs,
        )
        tetrahedral_strain_constraints = self._build_tetrahedral_strain_constraints(
            self.state,
            generated_tetrahedral_strain_specs,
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
        frame_controllers = self._build_soft_body_frame_controllers(
            self.state,
            generated_frame_assets,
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
            triangle_strain_constraints=triangle_strain_constraints,
            tetrahedral_strain_constraints=tetrahedral_strain_constraints,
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
            post_predict_controllers=tuple(post_predict_controllers) + tuple(frame_controllers),
            post_solve_controllers=tuple(frame_controllers),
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

    def triangle_strain_constraint_count(self) -> int:
        self._require_built()
        assert self.simulation is not None
        if self.simulation.triangle_strain_constraints is None:
            return 0
        return self.simulation.triangle_strain_constraints.count()

    def tetrahedral_strain_constraint_count(self) -> int:
        self._require_built()
        assert self.simulation is not None
        if self.simulation.tetrahedral_strain_constraints is None:
            return 0
        return self.simulation.tetrahedral_strain_constraints.count()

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
        np.ndarray,
        tuple[ParticleRange, ...],
        tuple[DistanceConstraintSpec, ...],
        tuple[TriangleStrainConstraintSpec, ...],
        tuple[TetrahedralStrainConstraintSpec, ...],
        tuple[ShapeMatchingConstraintSpec, ...],
        tuple[tuple[ParticleRange, np.ndarray, AssetTransform], ...],
        tuple[tuple[ParticleRange, np.ndarray, AssetTransform, str], ...],
    ]:
        position_chunks: list[np.ndarray] = []
        inv_mass_chunks: list[np.ndarray] = []
        phase_chunks: list[np.ndarray] = []
        body_id_chunks: list[np.ndarray] = []
        density_support_scale_chunks: list[np.ndarray] = []
        fluid_ranges: list[ParticleRange] = []
        generated_distance_specs: list[DistanceConstraintSpec] = []
        generated_triangle_strain_specs: list[TriangleStrainConstraintSpec] = []
        generated_tetrahedral_strain_specs: list[TetrahedralStrainConstraintSpec] = []
        generated_shape_specs: list[ShapeMatchingConstraintSpec] = []
        generated_kinematic_assets: list[tuple[ParticleRange, np.ndarray, AssetTransform]] = []
        generated_frame_assets: list[tuple[ParticleRange, np.ndarray, AssetTransform, str]] = []
        offset = 0
        next_body_id = 0

        for handle, spec in self._particle_specs:
            positions = _lattice_positions(spec.shape, spec.origin, spec.spacing)
            count = len(positions)
            inv_masses = np.full(count, 1.0 / spec.particle_mass, dtype=np.float32)
            phases = np.full(count, spec.phase, dtype=np.int32)
            body_ids = np.full(count, -1, dtype=np.int32)
            density_support_scales = np.zeros(count, dtype=np.float32)
            handle.range = ParticleRange(offset, count)
            offset += count
            position_chunks.append(positions)
            inv_mass_chunks.append(inv_masses)
            phase_chunks.append(phases)
            body_id_chunks.append(body_ids)
            density_support_scale_chunks.append(density_support_scales)

        for handle, spec in self._elastic_box_specs:
            positions, inv_masses, distance_spec = _elastic_box_particles_and_constraints(
                spec,
                offset,
            )
            count = len(positions)
            phases = np.full(count, spec.phase, dtype=np.int32)
            body_ids = np.full(count, -1, dtype=np.int32)
            density_support_scales = np.ones(count, dtype=np.float32)
            handle.range = ParticleRange(offset, count)
            offset += count
            position_chunks.append(positions)
            inv_mass_chunks.append(inv_masses)
            phase_chunks.append(phases)
            body_id_chunks.append(body_ids)
            density_support_scale_chunks.append(density_support_scales)
            generated_distance_specs.append(distance_spec)

        for handle, spec in self._cantilever_beam_specs:
            positions, inv_masses, triangle_spec = _cantilever_beam_particles_and_constraints(
                spec,
                offset,
            )
            count = len(positions)
            phases = np.full(count, spec.phase, dtype=np.int32)
            body_ids = np.full(count, -1, dtype=np.int32)
            density_support_scales = np.ones(count, dtype=np.float32)
            handle.range = ParticleRange(offset, count)
            offset += count
            position_chunks.append(positions)
            inv_mass_chunks.append(inv_masses)
            phase_chunks.append(phases)
            body_id_chunks.append(body_ids)
            density_support_scale_chunks.append(density_support_scales)
            generated_triangle_strain_specs.append(triangle_spec)

        for handle, spec in self._triangular_fem_cup_specs:
            positions, inv_masses, triangle_spec = _triangular_fem_cup_2d_particles_and_constraints(
                spec,
                offset,
            )
            count = len(positions)
            phases = np.full(count, spec.phase, dtype=np.int32)
            body_ids = np.full(count, -1, dtype=np.int32)
            density_support_scales = np.ones(count, dtype=np.float32)
            handle.range = ParticleRange(offset, count)
            particle_range = handle.range
            offset += count
            position_chunks.append(positions)
            inv_mass_chunks.append(inv_masses)
            phase_chunks.append(phases)
            body_id_chunks.append(body_ids)
            density_support_scale_chunks.append(density_support_scales)
            generated_triangle_strain_specs.append(triangle_spec)
            cup_local_positions = _local_positions_from_transformed_asset(
                positions,
                spec.transform,
            )
            if spec.motion.lower() == "kinematic":
                generated_kinematic_assets.append(
                    (particle_range, cup_local_positions, spec.transform)
                )
            elif spec.motion.lower() == "dynamic" and spec.frame_control.lower() != "free":
                generated_frame_assets.append(
                    (
                        particle_range,
                        cup_local_positions,
                        spec.transform,
                        spec.frame_control,
                    )
                )

        for handle, spec in self._tetrahedral_fem_cup_specs:
            positions, inv_masses, tetrahedral_spec = _tetrahedral_fem_cup_3d_particles_and_constraints(
                spec,
                offset,
            )
            count = len(positions)
            phases = np.full(count, spec.phase, dtype=np.int32)
            body_ids = np.full(count, -1, dtype=np.int32)
            density_support_scales = np.ones(count, dtype=np.float32)
            handle.range = ParticleRange(offset, count)
            offset += count
            position_chunks.append(positions)
            inv_mass_chunks.append(inv_masses)
            phase_chunks.append(phases)
            body_id_chunks.append(body_ids)
            density_support_scale_chunks.append(density_support_scales)
            generated_tetrahedral_strain_specs.append(tetrahedral_spec)

        for handle, spec in self._tetrahedral_cantilever_beam_specs:
            positions, inv_masses, tetrahedral_spec = (
                _tetrahedral_cantilever_beam_particles_and_constraints(
                    spec,
                    offset,
                )
            )
            count = len(positions)
            phases = np.full(count, spec.phase, dtype=np.int32)
            body_ids = np.full(count, -1, dtype=np.int32)
            density_support_scales = np.ones(count, dtype=np.float32)
            handle.range = ParticleRange(offset, count)
            offset += count
            position_chunks.append(positions)
            inv_mass_chunks.append(inv_masses)
            phase_chunks.append(phases)
            body_id_chunks.append(body_ids)
            density_support_scale_chunks.append(density_support_scales)
            generated_tetrahedral_strain_specs.append(tetrahedral_spec)

        for handle, spec in self._tetrahedral_shell_asset_specs:
            positions, inv_masses, tetrahedral_spec = (
                _tetrahedral_shell_asset_particles_and_constraints(
                    spec,
                    offset,
                )
            )
            count = len(positions)
            phases = np.full(count, spec.phase, dtype=np.int32)
            body_ids = np.full(count, -1, dtype=np.int32)
            density_support_scales = np.ones(count, dtype=np.float32)
            handle.range = ParticleRange(offset, count)
            offset += count
            position_chunks.append(positions)
            inv_mass_chunks.append(inv_masses)
            phase_chunks.append(phases)
            body_id_chunks.append(body_ids)
            density_support_scale_chunks.append(density_support_scales)
            generated_tetrahedral_strain_specs.append(tetrahedral_spec)

        for handle, spec in self._triangular_shell_asset_specs:
            positions, inv_masses, triangle_spec, distance_spec = (
                _triangular_shell_asset_particles_and_constraints(
                    spec,
                    offset,
                )
            )
            count = len(positions)
            phases = np.full(count, spec.phase, dtype=np.int32)
            body_ids = np.full(count, -1, dtype=np.int32)
            density_support_scales = np.ones(count, dtype=np.float32)
            handle.range = ParticleRange(offset, count)
            particle_range = handle.range
            offset += count
            position_chunks.append(positions)
            inv_mass_chunks.append(inv_masses)
            phase_chunks.append(phases)
            body_id_chunks.append(body_ids)
            density_support_scale_chunks.append(density_support_scales)
            generated_triangle_strain_specs.append(triangle_spec)
            if distance_spec is not None:
                generated_distance_specs.append(distance_spec)
            shell_local_positions = _local_positions_from_transformed_asset(
                positions,
                spec.transform,
            )
            if spec.motion.lower() == "kinematic":
                generated_kinematic_assets.append(
                    (particle_range, shell_local_positions, spec.transform)
                )
            elif spec.motion.lower() == "dynamic" and spec.frame_control.lower() != "free":
                # A prescribed shell frame is a rigid transform applied around
                # the already-built FEM shell. Green strain and hinge distances
                # are rotation-invariant, so this controls the cup pose without
                # replacing the triangular-shell XPBD constraints.
                generated_frame_assets.append(
                    (
                        particle_range,
                        shell_local_positions,
                        spec.transform,
                        spec.frame_control,
                    )
                )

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
            density_support_value = 1.0 if spec.participates_in_fluid_density else 0.0
            density_support_scales = np.full(
                count,
                density_support_value,
                dtype=np.float32,
            )
            next_body_id += 1

            particle_range = ParticleRange(offset, count)
            handle.range = particle_range
            offset += count
            position_chunks.append(samples.world_positions)
            inv_mass_chunks.append(inv_masses)
            phase_chunks.append(phases)
            body_id_chunks.append(body_ids)
            density_support_scale_chunks.append(density_support_scales)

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
            if motion == "dynamic" and spec.frame_control.lower() != "free":
                generated_frame_assets.append(
                    (
                        particle_range,
                        samples.local_positions,
                        spec.transform,
                        spec.frame_control,
                    )
                )

        for handle, spec in self._fluid_specs:
            positions = _lattice_positions(spec.shape, spec.origin, spec.spacing)
            count = len(positions)
            inv_masses = np.full(count, 1.0 / spec.particle_mass, dtype=np.float32)
            phases = np.full(count, spec.phase, dtype=np.int32)
            body_ids = np.full(count, -1, dtype=np.int32)
            density_support_scales = np.zeros(count, dtype=np.float32)
            particle_range = ParticleRange(offset, count)
            handle.range = particle_range
            fluid_ranges.append(particle_range)
            offset += count
            position_chunks.append(positions)
            inv_mass_chunks.append(inv_masses)
            phase_chunks.append(phases)
            body_id_chunks.append(body_ids)
            density_support_scale_chunks.append(density_support_scales)

        if not position_chunks:
            raise ValueError("Scene must contain at least one particle entity")

        return (
            np.concatenate(position_chunks).astype(np.float32),
            np.concatenate(inv_mass_chunks).astype(np.float32),
            np.concatenate(phase_chunks).astype(np.int32),
            np.concatenate(body_id_chunks).astype(np.int32),
            np.concatenate(density_support_scale_chunks).astype(np.float32),
            tuple(fluid_ranges),
            tuple(generated_distance_specs),
            tuple(generated_triangle_strain_specs),
            tuple(generated_tetrahedral_strain_specs),
            tuple(generated_shape_specs),
            tuple(generated_kinematic_assets),
            tuple(generated_frame_assets),
        )

    def _upload_state(
        self,
        positions: np.ndarray,
        inv_masses: np.ndarray,
        phases: np.ndarray,
        body_ids: np.ndarray,
        density_support_scales: np.ndarray,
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
        state.density_support_scale.from_numpy(density_support_scales)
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

    def _build_triangle_strain_constraints(
        self,
        state: SimulationState,
        generated_specs: tuple[TriangleStrainConstraintSpec, ...],
    ) -> TriangleStrainConstraints | None:
        triangle_count = sum(len(spec.particle_a) for spec in generated_specs)
        if triangle_count == 0:
            return None

        color_count = _triangle_color_count(generated_specs)
        constraints = TriangleStrainConstraints(
            triangle_count,
            state,
            color_count=color_count,
        )
        particle_a = np.zeros(triangle_count, dtype=np.int32)
        particle_b = np.zeros(triangle_count, dtype=np.int32)
        particle_c = np.zeros(triangle_count, dtype=np.int32)
        rest_gradients = np.zeros((triangle_count, 3, 2), dtype=np.float32)
        areas = np.zeros(triangle_count, dtype=np.float32)
        compliances = np.zeros((triangle_count, 3, 3), dtype=np.float32)
        damping_betas = np.zeros(triangle_count, dtype=np.float32)
        colors = np.zeros(triangle_count, dtype=np.int32)

        offset = 0
        for spec in generated_specs:
            count = len(spec.particle_a)
            if len(spec.particle_b) != count or len(spec.particle_c) != count:
                raise ValueError("triangle particle arrays must have matching lengths")
            if (
                len(spec.rest_gradients) != count
                or len(spec.areas) != count
                or len(spec.compliances) != count
            ):
                raise ValueError("triangle scalar arrays must match particle_a")
            if spec.damping_betas is not None and len(spec.damping_betas) != count:
                raise ValueError("triangle damping_betas length must match particle_a")
            particle_a[offset : offset + count] = np.asarray(spec.particle_a, dtype=np.int32)
            particle_b[offset : offset + count] = np.asarray(spec.particle_b, dtype=np.int32)
            particle_c[offset : offset + count] = np.asarray(spec.particle_c, dtype=np.int32)
            rest_gradients[offset : offset + count] = np.asarray(
                spec.rest_gradients,
                dtype=np.float32,
            )
            areas[offset : offset + count] = np.asarray(spec.areas, dtype=np.float32)
            compliances[offset : offset + count] = np.asarray(
                spec.compliances,
                dtype=np.float32,
            )
            if spec.damping_betas is not None:
                damping_betas[offset : offset + count] = np.asarray(
                    spec.damping_betas,
                    dtype=np.float32,
                )
            if spec.colors is not None:
                if len(spec.colors) != count:
                    raise ValueError("triangle colors length must match particle_a")
                colors[offset : offset + count] = np.asarray(spec.colors, dtype=np.int32)
            offset += count

        constraints.triangle_count[None] = triangle_count
        constraints.particle_a.from_numpy(particle_a)
        constraints.particle_b.from_numpy(particle_b)
        constraints.particle_c.from_numpy(particle_c)
        constraints.rest_grad.from_numpy(rest_gradients)
        constraints.area.from_numpy(areas)
        constraints.compliance.from_numpy(compliances)
        constraints.damping_beta.from_numpy(damping_betas)
        constraints.color.from_numpy(colors)
        constraints.lambda_accum.from_numpy(
            np.zeros((triangle_count, 3), dtype=np.float32),
        )
        return constraints

    def _build_tetrahedral_strain_constraints(
        self,
        state: SimulationState,
        generated_specs: tuple[TetrahedralStrainConstraintSpec, ...],
    ) -> TetrahedralStrainConstraints | None:
        tetrahedron_count = sum(len(spec.particle_a) for spec in generated_specs)
        if tetrahedron_count == 0:
            return None

        color_count = _tetrahedral_color_count(generated_specs)
        constraints = TetrahedralStrainConstraints(
            tetrahedron_count,
            state,
            color_count=color_count,
        )
        particle_a = np.zeros(tetrahedron_count, dtype=np.int32)
        particle_b = np.zeros(tetrahedron_count, dtype=np.int32)
        particle_c = np.zeros(tetrahedron_count, dtype=np.int32)
        particle_d = np.zeros(tetrahedron_count, dtype=np.int32)
        rest_gradients = np.zeros((tetrahedron_count, 4, 3), dtype=np.float32)
        volumes = np.zeros(tetrahedron_count, dtype=np.float32)
        compliances = np.zeros((tetrahedron_count, 6, 6), dtype=np.float32)
        damping_betas = np.zeros(tetrahedron_count, dtype=np.float32)
        colors = np.zeros(tetrahedron_count, dtype=np.int32)

        offset = 0
        for spec in generated_specs:
            count = len(spec.particle_a)
            if (
                len(spec.particle_b) != count
                or len(spec.particle_c) != count
                or len(spec.particle_d) != count
            ):
                raise ValueError("tetrahedron particle arrays must have matching lengths")
            if (
                len(spec.rest_gradients) != count
                or len(spec.volumes) != count
                or len(spec.compliances) != count
            ):
                raise ValueError("tetrahedron scalar arrays must match particle_a")
            if spec.damping_betas is not None and len(spec.damping_betas) != count:
                raise ValueError("tetrahedron damping_betas length must match particle_a")
            particle_a[offset : offset + count] = np.asarray(spec.particle_a, dtype=np.int32)
            particle_b[offset : offset + count] = np.asarray(spec.particle_b, dtype=np.int32)
            particle_c[offset : offset + count] = np.asarray(spec.particle_c, dtype=np.int32)
            particle_d[offset : offset + count] = np.asarray(spec.particle_d, dtype=np.int32)
            rest_gradients[offset : offset + count] = np.asarray(
                spec.rest_gradients,
                dtype=np.float32,
            )
            volumes[offset : offset + count] = np.asarray(spec.volumes, dtype=np.float32)
            compliances[offset : offset + count] = np.asarray(
                spec.compliances,
                dtype=np.float32,
            )
            if spec.damping_betas is not None:
                damping_betas[offset : offset + count] = np.asarray(
                    spec.damping_betas,
                    dtype=np.float32,
                )
            if spec.colors is not None:
                if len(spec.colors) != count:
                    raise ValueError("tetrahedron colors length must match particle_a")
                colors[offset : offset + count] = np.asarray(spec.colors, dtype=np.int32)
            offset += count

        constraints.tetrahedron_count[None] = tetrahedron_count
        constraints.particle_a.from_numpy(particle_a)
        constraints.particle_b.from_numpy(particle_b)
        constraints.particle_c.from_numpy(particle_c)
        constraints.particle_d.from_numpy(particle_d)
        constraints.rest_grad.from_numpy(rest_gradients)
        constraints.volume.from_numpy(volumes)
        constraints.compliance.from_numpy(compliances)
        constraints.damping_beta.from_numpy(damping_betas)
        constraints.color.from_numpy(colors)
        constraints.lambda_accum.from_numpy(
            np.zeros((tetrahedron_count, 6), dtype=np.float32),
        )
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

    def _build_soft_body_frame_controllers(
        self,
        state: SimulationState,
        generated_assets: tuple[tuple[ParticleRange, np.ndarray, AssetTransform, str], ...],
    ) -> list[SceneController]:
        controllers: list[SceneController] = []
        for particle_range, local_positions, transform, frame_control in generated_assets:
            mode = frame_control.lower()
            controllers.append(
                SoftBodyFrameController(
                    state=state,
                    particle_range=particle_range,
                    local_positions=local_positions,
                    transform=transform,
                    lock_translation=mode in ("center_fixed", "fixed_frame"),
                    lock_rotation=mode == "fixed_frame",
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
            max_contacts=state.max_particles * collider_count * 6,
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
        for _, spec in self._cantilever_beam_specs:
            _validate_cantilever_beam(spec)
        for _, spec in self._triangular_fem_cup_specs:
            _validate_triangular_fem_cup_2d(spec)
        for _, spec in self._tetrahedral_fem_cup_specs:
            _validate_tetrahedral_fem_cup_3d(spec)
        for _, spec in self._tetrahedral_cantilever_beam_specs:
            _validate_tetrahedral_cantilever_beam(spec)
        for _, spec in self._tetrahedral_shell_asset_specs:
            _validate_tetrahedral_shell_asset(spec)
        for _, spec in self._triangular_shell_asset_specs:
            _validate_triangular_shell_asset(spec)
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
            f"{len(self._particle_specs) + len(self._elastic_box_specs) + len(self._cantilever_beam_specs) + len(self._triangular_fem_cup_specs) + len(self._tetrahedral_fem_cup_specs) + len(self._tetrahedral_cantilever_beam_specs) + len(self._tetrahedral_shell_asset_specs) + len(self._triangular_shell_asset_specs) + len(self._asset_specs) + len(self._fluid_specs)}"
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
    if spec.frame_control.lower() not in ("free", "center_fixed", "fixed_frame"):
        raise ValueError("asset frame_control must be 'free', 'center_fixed', or 'fixed_frame'")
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
    if transform.rotation_min_euler is not None:
        _validate_vec3(transform.rotation_min_euler, "asset rotation_min_euler")
    if transform.rotation_max_euler is not None:
        _validate_vec3(transform.rotation_max_euler, "asset rotation_max_euler")
    if transform.rotation_min_euler is not None and transform.rotation_max_euler is not None:
        if any(
            transform.rotation_min_euler[i] > transform.rotation_max_euler[i]
            for i in range(3)
        ):
            raise ValueError("asset rotation_min_euler must not exceed rotation_max_euler")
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


def _validate_cantilever_beam(spec: CantileverBeamSpec) -> None:
    _validate_vec3(spec.origin, "cantilever origin")
    if spec.length <= 0.0:
        raise ValueError("cantilever length must be positive")
    if spec.height <= 0.0:
        raise ValueError("cantilever height must be positive")
    if spec.segments_x < 1:
        raise ValueError("cantilever segments_x must be at least 1")
    if spec.segments_y < 1:
        raise ValueError("cantilever segments_y must be at least 1")
    if spec.thickness <= 0.0:
        raise ValueError("cantilever thickness must be positive")
    if spec.density <= 0.0:
        raise ValueError("cantilever density must be positive")
    if spec.youngs_modulus <= 0.0:
        raise ValueError("cantilever youngs_modulus must be positive")
    if spec.poisson_ratio < 0.0 or spec.poisson_ratio >= 0.49:
        raise ValueError("cantilever poisson_ratio must be in [0, 0.49)")
    if spec.damping_beta < 0.0:
        raise ValueError("cantilever damping_beta must be non-negative")


def _validate_triangular_fem_cup_2d(spec: TriangularFemCup2DSpec) -> None:
    _validate_vec3(spec.origin, "triangular FEM cup origin")
    if spec.width <= 0.0:
        raise ValueError("triangular FEM cup width must be positive")
    if spec.height <= 0.0:
        raise ValueError("triangular FEM cup height must be positive")
    if spec.wall_thickness <= 0.0:
        raise ValueError("triangular FEM cup wall_thickness must be positive")
    if spec.wall_thickness >= spec.width * 0.5:
        raise ValueError("triangular FEM cup wall_thickness must be less than half width")
    if spec.wall_thickness >= spec.height:
        raise ValueError("triangular FEM cup wall_thickness must be less than height")
    if spec.segments_x < 2:
        raise ValueError("triangular FEM cup segments_x must be at least 2")
    if spec.segments_y < 2:
        raise ValueError("triangular FEM cup segments_y must be at least 2")
    dx = spec.width / float(spec.segments_x)
    dy = spec.height / float(spec.segments_y)
    tolerance = 1.0e-9
    if spec.wall_thickness + tolerance < 0.5 * dx or spec.wall_thickness + tolerance < 0.5 * dy:
        raise ValueError("triangular FEM cup wall_thickness is too thin for the grid")
    if spec.thickness <= 0.0:
        raise ValueError("triangular FEM cup thickness must be positive")
    if spec.density <= 0.0:
        raise ValueError("triangular FEM cup density must be positive")
    if spec.youngs_modulus <= 0.0:
        raise ValueError("triangular FEM cup youngs_modulus must be positive")
    if spec.poisson_ratio < 0.0 or spec.poisson_ratio >= 0.49:
        raise ValueError("triangular FEM cup poisson_ratio must be in [0, 0.49)")
    if spec.damping_beta < 0.0:
        raise ValueError("triangular FEM cup damping_beta must be non-negative")
    if spec.motion.lower() not in ("dynamic", "fixed", "kinematic"):
        raise ValueError("triangular FEM cup motion must be 'dynamic', 'fixed', or 'kinematic'")
    if spec.frame_control.lower() not in ("free", "center_fixed", "fixed_frame"):
        raise ValueError(
            "triangular FEM cup frame_control must be 'free', 'center_fixed', or 'fixed_frame'"
        )
    _validate_asset_transform(spec.transform)


def _validate_tetrahedral_fem_cup_3d(spec: TetrahedralFemCup3DSpec) -> None:
    _validate_vec3(spec.origin, "tetrahedral FEM cup origin")
    if spec.width <= 0.0:
        raise ValueError("tetrahedral FEM cup width must be positive")
    if spec.height <= 0.0:
        raise ValueError("tetrahedral FEM cup height must be positive")
    if spec.depth <= 0.0:
        raise ValueError("tetrahedral FEM cup depth must be positive")
    if spec.wall_thickness <= 0.0:
        raise ValueError("tetrahedral FEM cup wall_thickness must be positive")
    if spec.wall_thickness >= spec.width * 0.5:
        raise ValueError("tetrahedral FEM cup wall_thickness must be less than half width")
    if spec.wall_thickness >= spec.depth * 0.5:
        raise ValueError("tetrahedral FEM cup wall_thickness must be less than half depth")
    if spec.wall_thickness >= spec.height:
        raise ValueError("tetrahedral FEM cup wall_thickness must be less than height")
    if spec.segments_x < 2 or spec.segments_y < 2 or spec.segments_z < 2:
        raise ValueError("tetrahedral FEM cup segment counts must be at least 2")
    dx = spec.width / float(spec.segments_x)
    dy = spec.height / float(spec.segments_y)
    dz = spec.depth / float(spec.segments_z)
    tolerance = 1.0e-9
    if (
        spec.wall_thickness + tolerance < 0.5 * dx
        or spec.wall_thickness + tolerance < 0.5 * dy
        or spec.wall_thickness + tolerance < 0.5 * dz
    ):
        raise ValueError("tetrahedral FEM cup wall_thickness is too thin for the grid")
    if spec.density <= 0.0:
        raise ValueError("tetrahedral FEM cup density must be positive")
    if spec.youngs_modulus <= 0.0:
        raise ValueError("tetrahedral FEM cup youngs_modulus must be positive")
    if spec.poisson_ratio < 0.0 or spec.poisson_ratio >= 0.49:
        raise ValueError("tetrahedral FEM cup poisson_ratio must be in [0, 0.49)")
    if spec.damping_beta < 0.0:
        raise ValueError("tetrahedral FEM cup damping_beta must be non-negative")


def _validate_tetrahedral_cantilever_beam(
    spec: TetrahedralCantileverBeamSpec,
) -> None:
    _validate_vec3(spec.origin, "tetrahedral cantilever origin")
    if spec.length <= 0.0:
        raise ValueError("tetrahedral cantilever length must be positive")
    if spec.height <= 0.0:
        raise ValueError("tetrahedral cantilever height must be positive")
    if spec.depth <= 0.0:
        raise ValueError("tetrahedral cantilever depth must be positive")
    if spec.segments_x < 1:
        raise ValueError("tetrahedral cantilever segments_x must be at least 1")
    if spec.segments_y < 1:
        raise ValueError("tetrahedral cantilever segments_y must be at least 1")
    if spec.segments_z < 1:
        raise ValueError("tetrahedral cantilever segments_z must be at least 1")
    if spec.density <= 0.0:
        raise ValueError("tetrahedral cantilever density must be positive")
    if spec.youngs_modulus <= 0.0:
        raise ValueError("tetrahedral cantilever youngs_modulus must be positive")
    if spec.poisson_ratio < 0.0 or spec.poisson_ratio >= 0.49:
        raise ValueError("tetrahedral cantilever poisson_ratio must be in [0, 0.49)")
    if spec.damping_beta < 0.0:
        raise ValueError("tetrahedral cantilever damping_beta must be non-negative")


def _validate_tetrahedral_shell_asset(spec: TetrahedralShellAssetSpec) -> None:
    if not Path(spec.path).exists():
        raise ValueError(f"tetrahedral shell asset path does not exist: {spec.path}")
    if spec.voxel_pitch <= 0.0:
        raise ValueError("tetrahedral shell asset voxel_pitch must be positive")
    if spec.density <= 0.0:
        raise ValueError("tetrahedral shell asset density must be positive")
    if spec.youngs_modulus <= 0.0:
        raise ValueError("tetrahedral shell asset youngs_modulus must be positive")
    if spec.poisson_ratio < 0.0 or spec.poisson_ratio >= 0.49:
        raise ValueError("tetrahedral shell asset poisson_ratio must be in [0, 0.49)")
    if spec.damping_beta < 0.0:
        raise ValueError("tetrahedral shell asset damping_beta must be non-negative")
    _validate_asset_transform(spec.transform)


def _validate_triangular_shell_asset(spec: TriangularShellAssetSpec) -> None:
    if not Path(spec.path).exists():
        raise ValueError(f"triangular shell asset path does not exist: {spec.path}")
    if spec.cluster_pitch < 0.0:
        raise ValueError("triangular shell asset cluster_pitch must be non-negative")
    if spec.max_edge_length < 0.0:
        raise ValueError("triangular shell asset max_edge_length must be non-negative")
    if spec.thickness <= 0.0:
        raise ValueError("triangular shell asset thickness must be positive")
    if spec.density <= 0.0:
        raise ValueError("triangular shell asset density must be positive")
    if spec.youngs_modulus <= 0.0:
        raise ValueError("triangular shell asset youngs_modulus must be positive")
    if spec.poisson_ratio < 0.0 or spec.poisson_ratio >= 0.49:
        raise ValueError("triangular shell asset poisson_ratio must be in [0, 0.49)")
    if spec.damping_beta < 0.0:
        raise ValueError("triangular shell asset damping_beta must be non-negative")
    if spec.bending_compliance < 0.0:
        raise ValueError("triangular shell asset bending_compliance must be non-negative")
    if spec.bending_damping_beta < 0.0:
        raise ValueError("triangular shell asset bending_damping_beta must be non-negative")
    if spec.motion.lower() not in ("dynamic", "fixed", "kinematic"):
        raise ValueError("triangular shell asset motion must be 'dynamic', 'fixed', or 'kinematic'")
    if spec.frame_control.lower() not in ("free", "center_fixed", "fixed_frame"):
        raise ValueError(
            "triangular shell asset frame_control must be 'free', 'center_fixed', or 'fixed_frame'"
        )
    _validate_asset_transform(spec.transform)


def _local_positions_from_transformed_asset(
    positions: np.ndarray,
    transform: AssetTransform,
) -> np.ndarray:
    rotation = rotation_matrix_xyz(transform.rotation_euler)
    translation = np.asarray(transform.translation, dtype=np.float32)
    return np.ascontiguousarray(
        (np.asarray(positions, dtype=np.float32) - translation[None, :]) @ rotation,
        dtype=np.float32,
    )


def _apply_asset_transform_to_positions(
    positions: np.ndarray,
    transform: AssetTransform,
) -> np.ndarray:
    if isinstance(transform.scale, tuple):
        scale = np.asarray(transform.scale, dtype=np.float32)
    else:
        scale = np.full(3, float(transform.scale), dtype=np.float32)
    rotation = rotation_matrix_xyz(transform.rotation_euler)
    translation = np.asarray(transform.translation, dtype=np.float32)
    scaled = np.asarray(positions, dtype=np.float32) * scale[None, :]
    return np.ascontiguousarray(
        scaled @ rotation.T + translation[None, :],
        dtype=np.float32,
    )


def _cantilever_beam_particles_and_constraints(
    spec: CantileverBeamSpec,
    global_offset: int,
) -> tuple[np.ndarray, np.ndarray, TriangleStrainConstraintSpec]:
    nx = spec.segments_x + 1
    ny = spec.segments_y + 1
    dx = spec.length / float(spec.segments_x)
    dy = spec.height / float(spec.segments_y)

    positions = np.zeros((nx * ny, 3), dtype=np.float32)
    masses = np.zeros(nx * ny, dtype=np.float64)

    def local_index(ix: int, iy: int) -> int:
        return iy * nx + ix

    for iy in range(ny):
        for ix in range(nx):
            positions[local_index(ix, iy)] = (
                spec.origin[0] + dx * ix,
                spec.origin[1] + dy * iy,
                spec.origin[2],
            )

    local_triangles: list[tuple[int, int, int]] = []
    for iy in range(spec.segments_y):
        for ix in range(spec.segments_x):
            p00 = local_index(ix, iy)
            p10 = local_index(ix + 1, iy)
            p01 = local_index(ix, iy + 1)
            p11 = local_index(ix + 1, iy + 1)
            local_triangles.append((p00, p10, p11))
            local_triangles.append((p00, p11, p01))

    lame_mu = spec.youngs_modulus / (2.0 * (1.0 + spec.poisson_ratio))
    lame_lambda = (
        spec.youngs_modulus
        * spec.poisson_ratio
        / ((1.0 + spec.poisson_ratio) * (1.0 - 2.0 * spec.poisson_ratio))
    )
    stiffness = np.array(
        [
            [lame_lambda + 2.0 * lame_mu, lame_lambda, 0.0],
            [lame_lambda, lame_lambda + 2.0 * lame_mu, 0.0],
            [0.0, 0.0, 2.0 * lame_mu],
        ],
        dtype=np.float64,
    )
    material_compliance = np.linalg.inv(stiffness)

    particle_a: list[int] = []
    particle_b: list[int] = []
    particle_c: list[int] = []
    rest_gradients: list[list[tuple[float, float]]] = []
    areas: list[float] = []
    compliances: list[list[list[float]]] = []
    damping_betas: list[float] = []

    for a, b, c in local_triangles:
        area, gradients = _triangle_area_and_rest_gradients(positions, a, b, c)
        if area <= 0.0:
            raise ValueError("cantilever triangles must have positive rest area")

        triangle_mass = spec.density * area * spec.thickness
        for local in (a, b, c):
            masses[local] += triangle_mass / 3.0

        particle_a.append(global_offset + a)
        particle_b.append(global_offset + b)
        particle_c.append(global_offset + c)
        rest_gradients.append(gradients)
        areas.append(area)
        compliances.append(
            (material_compliance / (area * spec.thickness)).astype(np.float32).tolist()
        )
        damping_betas.append(spec.damping_beta)

    inv_masses = np.zeros(nx * ny, dtype=np.float32)
    for iy in range(ny):
        for ix in range(nx):
            local = local_index(ix, iy)
            fixed = spec.fix_left and ix == 0
            if not fixed:
                inv_masses[local] = 1.0 / float(masses[local])

    colors = _color_triangles_greedy(particle_a, particle_b, particle_c)
    return (
        positions,
        inv_masses,
        TriangleStrainConstraintSpec(
            particle_a=particle_a,
            particle_b=particle_b,
            particle_c=particle_c,
            rest_gradients=rest_gradients,
            areas=areas,
            compliances=compliances,
            damping_betas=damping_betas,
            colors=colors,
        ),
    )


def _triangular_shell_asset_particles_and_constraints(
    spec: TriangularShellAssetSpec,
    global_offset: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    TriangleStrainConstraintSpec,
    DistanceConstraintSpec | None,
]:
    shell = triangular_shell_from_mesh(
        spec.path,
        transform=spec.transform,
        cluster_pitch=spec.cluster_pitch,
        max_edge_length=spec.max_edge_length,
    )
    positions = shell.positions
    faces = shell.faces
    masses = np.zeros(len(positions), dtype=np.float64)

    lame_mu = spec.youngs_modulus / (2.0 * (1.0 + spec.poisson_ratio))
    lame_lambda = (
        spec.youngs_modulus
        * spec.poisson_ratio
        / ((1.0 + spec.poisson_ratio) * (1.0 - 2.0 * spec.poisson_ratio))
    )
    stiffness = np.array(
        [
            [lame_lambda + 2.0 * lame_mu, lame_lambda, 0.0],
            [lame_lambda, lame_lambda + 2.0 * lame_mu, 0.0],
            [0.0, 0.0, 2.0 * lame_mu],
        ],
        dtype=np.float64,
    )
    material_compliance = np.linalg.inv(stiffness)

    particle_a: list[int] = []
    particle_b: list[int] = []
    particle_c: list[int] = []
    rest_gradients: list[list[tuple[float, float]]] = []
    areas: list[float] = []
    compliances: list[list[list[float]]] = []
    damping_betas: list[float] = []

    for face in faces:
        a, b, c = (int(face[0]), int(face[1]), int(face[2]))
        area, gradients = _surface_triangle_area_and_rest_gradients(positions, a, b, c)
        if area <= 0.0:
            continue

        triangle_mass = spec.density * area * spec.thickness
        for local in (a, b, c):
            masses[local] += triangle_mass / 3.0

        particle_a.append(global_offset + a)
        particle_b.append(global_offset + b)
        particle_c.append(global_offset + c)
        rest_gradients.append(gradients)
        areas.append(area)
        compliances.append(
            (material_compliance / (area * spec.thickness)).astype(np.float32).tolist()
        )
        damping_betas.append(spec.damping_beta)

    if not particle_a:
        raise ValueError("triangular shell asset produced no valid triangles")

    bottom_y = float(np.min(positions[:, 1]))
    fixed_limit_y = bottom_y + max(spec.cluster_pitch, spec.thickness) * 1.5
    inv_masses = np.zeros(len(positions), dtype=np.float32)
    if spec.motion.lower() == "dynamic":
        for local, position in enumerate(positions):
            fixed = spec.fix_bottom and float(position[1]) <= fixed_limit_y
            if not fixed:
                if masses[local] <= 0.0:
                    raise ValueError("triangular shell asset vertex has zero lumped mass")
                inv_masses[local] = 1.0 / float(masses[local])

    triangle_colors = _color_triangles_greedy(particle_a, particle_b, particle_c)
    triangle_spec = TriangleStrainConstraintSpec(
        particle_a=particle_a,
        particle_b=particle_b,
        particle_c=particle_c,
        rest_gradients=rest_gradients,
        areas=areas,
        compliances=compliances,
        damping_betas=damping_betas,
        colors=triangle_colors,
    )
    bending_spec = _triangular_shell_bending_distance_constraints(
        positions,
        faces,
        global_offset,
        spec.bending_compliance,
        spec.bending_damping_beta,
    )
    return (
        positions,
        inv_masses,
        triangle_spec,
        bending_spec,
    )


def _surface_triangle_area_and_rest_gradients(
    positions: np.ndarray,
    a: int,
    b: int,
    c: int,
) -> tuple[float, list[tuple[float, float]]]:
    pa = positions[a].astype(np.float64)
    pb = positions[b].astype(np.float64)
    pc = positions[c].astype(np.float64)
    edge_ab = pb - pa
    edge_ac = pc - pa
    normal = np.cross(edge_ab, edge_ac)
    area = 0.5 * float(np.linalg.norm(normal))
    if area <= 0.0:
        return 0.0, [(0.0, 0.0), (0.0, 0.0), (0.0, 0.0)]

    u = edge_ab / float(np.linalg.norm(edge_ab))
    n = normal / float(np.linalg.norm(normal))
    v = np.cross(n, u)
    local_b = (float(np.dot(edge_ab, u)), 0.0)
    local_c = (float(np.dot(edge_ac, u)), float(np.dot(edge_ac, v)))
    rest_edges = np.array(
        [
            [local_b[0], local_c[0]],
            [local_b[1], local_c[1]],
        ],
        dtype=np.float64,
    )
    inverse_edges = np.linalg.inv(rest_edges)
    grad_b = inverse_edges[0]
    grad_c = inverse_edges[1]
    grad_a = -grad_b - grad_c
    return (
        area,
        [
            (float(grad_a[0]), float(grad_a[1])),
            (float(grad_b[0]), float(grad_b[1])),
            (float(grad_c[0]), float(grad_c[1])),
        ],
    )


def _triangular_shell_bending_distance_constraints(
    positions: np.ndarray,
    faces: np.ndarray,
    global_offset: int,
    compliance: float,
    damping_beta: float,
) -> DistanceConstraintSpec | None:
    if compliance <= 0.0:
        return None

    edge_to_opposites: dict[tuple[int, int], list[int]] = {}
    for face in faces:
        a, b, c = (int(face[0]), int(face[1]), int(face[2]))
        for i, j, opposite in ((a, b, c), (b, c, a), (c, a, b)):
            key = (i, j) if i < j else (j, i)
            edge_to_opposites.setdefault(key, []).append(opposite)

    edge_params: dict[tuple[int, int], tuple[float, float]] = {}
    for opposites in edge_to_opposites.values():
        if len(opposites) == 2 and opposites[0] != opposites[1]:
            _add_unique_edge(
                edge_params,
                opposites[0],
                opposites[1],
                compliance,
                damping_beta,
            )

    if not edge_params:
        return None

    particle_i: list[int] = []
    particle_j: list[int] = []
    rest_lengths: list[float] = []
    compliances: list[float] = []
    damping_betas: list[float] = []
    for (local_i, local_j), (edge_compliance, edge_damping_beta) in edge_params.items():
        particle_i.append(global_offset + local_i)
        particle_j.append(global_offset + local_j)
        delta = positions[local_i] - positions[local_j]
        rest_lengths.append(float(np.sqrt(np.dot(delta, delta))))
        compliances.append(edge_compliance)
        damping_betas.append(edge_damping_beta)

    colors = _color_edges_greedy(particle_i, particle_j)
    return DistanceConstraintSpec(
        particle_i=particle_i,
        particle_j=particle_j,
        rest_lengths=rest_lengths,
        compliances=compliances,
        damping_betas=damping_betas,
        colors=colors,
    )


def _tetrahedral_cantilever_beam_particles_and_constraints(
    spec: TetrahedralCantileverBeamSpec,
    global_offset: int,
) -> tuple[np.ndarray, np.ndarray, TetrahedralStrainConstraintSpec]:
    nx = spec.segments_x + 1
    ny = spec.segments_y + 1
    nz = spec.segments_z + 1
    dx = spec.length / float(spec.segments_x)
    dy = spec.height / float(spec.segments_y)
    dz = spec.depth / float(spec.segments_z)

    positions = np.zeros((nx * ny * nz, 3), dtype=np.float32)
    masses = np.zeros(nx * ny * nz, dtype=np.float64)

    def local_index(ix: int, iy: int, iz: int) -> int:
        return (iz * ny + iy) * nx + ix

    for iz in range(nz):
        for iy in range(ny):
            for ix in range(nx):
                positions[local_index(ix, iy, iz)] = (
                    spec.origin[0] + dx * ix,
                    spec.origin[1] + dy * iy,
                    spec.origin[2] + dz * iz,
                )

    local_tetrahedra: list[tuple[int, int, int, int]] = []
    for iz in range(spec.segments_z):
        for iy in range(spec.segments_y):
            for ix in range(spec.segments_x):
                p000 = local_index(ix, iy, iz)
                p100 = local_index(ix + 1, iy, iz)
                p010 = local_index(ix, iy + 1, iz)
                p110 = local_index(ix + 1, iy + 1, iz)
                p001 = local_index(ix, iy, iz + 1)
                p101 = local_index(ix + 1, iy, iz + 1)
                p011 = local_index(ix, iy + 1, iz + 1)
                p111 = local_index(ix + 1, iy + 1, iz + 1)
                local_tetrahedra.extend(
                    (
                        (p000, p100, p110, p111),
                        (p000, p110, p010, p111),
                        (p000, p010, p011, p111),
                        (p000, p011, p001, p111),
                        (p000, p001, p101, p111),
                        (p000, p101, p100, p111),
                    )
                )

    lame_mu = spec.youngs_modulus / (2.0 * (1.0 + spec.poisson_ratio))
    lame_lambda = (
        spec.youngs_modulus
        * spec.poisson_ratio
        / ((1.0 + spec.poisson_ratio) * (1.0 - 2.0 * spec.poisson_ratio))
    )
    # C stores tensor shear strains E_ij. Using 4mu on shear diagonals keeps
    # 0.5 * C^T K C equivalent to the isotropic StVK strain energy density.
    stiffness = np.array(
        [
            [lame_lambda + 2.0 * lame_mu, lame_lambda, lame_lambda, 0.0, 0.0, 0.0],
            [lame_lambda, lame_lambda + 2.0 * lame_mu, lame_lambda, 0.0, 0.0, 0.0],
            [lame_lambda, lame_lambda, lame_lambda + 2.0 * lame_mu, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 4.0 * lame_mu, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 4.0 * lame_mu, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 4.0 * lame_mu],
        ],
        dtype=np.float64,
    )
    material_compliance = np.linalg.inv(stiffness)

    particle_a: list[int] = []
    particle_b: list[int] = []
    particle_c: list[int] = []
    particle_d: list[int] = []
    rest_gradients: list[list[tuple[float, float, float]]] = []
    volumes: list[float] = []
    compliances: list[list[list[float]]] = []
    damping_betas: list[float] = []

    for tetrahedron in local_tetrahedra:
        oriented, volume, gradients = _tetrahedron_volume_and_rest_gradients(
            positions,
            tetrahedron,
        )
        if volume <= 0.0:
            raise ValueError("tetrahedral cantilever tetrahedra must have positive volume")
        a, b, c, d = oriented

        tetrahedron_mass = spec.density * volume
        for local in (a, b, c, d):
            masses[local] += tetrahedron_mass / 4.0

        particle_a.append(global_offset + a)
        particle_b.append(global_offset + b)
        particle_c.append(global_offset + c)
        particle_d.append(global_offset + d)
        rest_gradients.append(gradients)
        volumes.append(volume)
        compliances.append((material_compliance / volume).astype(np.float32).tolist())
        damping_betas.append(spec.damping_beta)

    inv_masses = np.zeros(nx * ny * nz, dtype=np.float32)
    for iz in range(nz):
        for iy in range(ny):
            for ix in range(nx):
                local = local_index(ix, iy, iz)
                fixed = spec.fix_left and ix == 0
                if not fixed:
                    if masses[local] <= 0.0:
                        raise ValueError("tetrahedral cantilever vertex has zero lumped mass")
                    inv_masses[local] = 1.0 / float(masses[local])

    colors = _color_tetrahedra_greedy(particle_a, particle_b, particle_c, particle_d)
    return (
        positions,
        inv_masses,
        TetrahedralStrainConstraintSpec(
            particle_a=particle_a,
            particle_b=particle_b,
            particle_c=particle_c,
            particle_d=particle_d,
            rest_gradients=rest_gradients,
            volumes=volumes,
            compliances=compliances,
            damping_betas=damping_betas,
            colors=colors,
        ),
    )


def _tetrahedral_shell_asset_particles_and_constraints(
    spec: TetrahedralShellAssetSpec,
    global_offset: int,
) -> tuple[np.ndarray, np.ndarray, TetrahedralStrainConstraintSpec]:
    shell = tetrahedralize_mesh_surface_shell(
        spec.path,
        voxel_pitch=spec.voxel_pitch,
        transform=spec.transform,
    )
    positions = shell.positions
    if len(shell.tetrahedra) == 0:
        raise ValueError("tetrahedral shell asset produced no tetrahedra")

    masses = np.zeros(len(positions), dtype=np.float64)

    lame_mu = spec.youngs_modulus / (2.0 * (1.0 + spec.poisson_ratio))
    lame_lambda = (
        spec.youngs_modulus
        * spec.poisson_ratio
        / ((1.0 + spec.poisson_ratio) * (1.0 - 2.0 * spec.poisson_ratio))
    )
    # C stores tensor shear strains E_ij. Using 4mu on shear diagonals keeps
    # 0.5 * C^T K C equivalent to isotropic StVK energy density.
    stiffness = np.array(
        [
            [lame_lambda + 2.0 * lame_mu, lame_lambda, lame_lambda, 0.0, 0.0, 0.0],
            [lame_lambda, lame_lambda + 2.0 * lame_mu, lame_lambda, 0.0, 0.0, 0.0],
            [lame_lambda, lame_lambda, lame_lambda + 2.0 * lame_mu, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 4.0 * lame_mu, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 4.0 * lame_mu, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 4.0 * lame_mu],
        ],
        dtype=np.float64,
    )
    material_compliance = np.linalg.inv(stiffness)

    particle_a: list[int] = []
    particle_b: list[int] = []
    particle_c: list[int] = []
    particle_d: list[int] = []
    rest_gradients: list[list[tuple[float, float, float]]] = []
    volumes: list[float] = []
    compliances: list[list[list[float]]] = []
    damping_betas: list[float] = []

    for tetrahedron in shell.tetrahedra:
        oriented, volume, gradients = _tetrahedron_volume_and_rest_gradients(
            positions,
            tetrahedron,
        )
        if volume <= 0.0:
            raise ValueError("tetrahedral shell asset tetrahedra must have positive volume")
        a, b, c, d = oriented

        tetrahedron_mass = spec.density * volume
        for local in (a, b, c, d):
            masses[local] += tetrahedron_mass / 4.0

        particle_a.append(global_offset + a)
        particle_b.append(global_offset + b)
        particle_c.append(global_offset + c)
        particle_d.append(global_offset + d)
        rest_gradients.append(gradients)
        volumes.append(volume)
        compliances.append((material_compliance / volume).astype(np.float32).tolist())
        damping_betas.append(spec.damping_beta)

    bottom_y = float(np.min(positions[:, 1]))
    fixed_limit_y = bottom_y + 0.75 * spec.voxel_pitch
    inv_masses = np.zeros(len(positions), dtype=np.float32)
    for local, position in enumerate(positions):
        fixed = spec.fix_bottom and float(position[1]) <= fixed_limit_y
        if not fixed:
            if masses[local] <= 0.0:
                raise ValueError("tetrahedral shell asset vertex has zero lumped mass")
            inv_masses[local] = 1.0 / float(masses[local])

    colors = _color_tetrahedra_greedy(particle_a, particle_b, particle_c, particle_d)
    return (
        positions,
        inv_masses,
        TetrahedralStrainConstraintSpec(
            particle_a=particle_a,
            particle_b=particle_b,
            particle_c=particle_c,
            particle_d=particle_d,
            rest_gradients=rest_gradients,
            volumes=volumes,
            compliances=compliances,
            damping_betas=damping_betas,
            colors=colors,
        ),
    )


def _triangular_fem_cup_2d_particles_and_constraints(
    spec: TriangularFemCup2DSpec,
    global_offset: int,
) -> tuple[np.ndarray, np.ndarray, TriangleStrainConstraintSpec]:
    dx = spec.width / float(spec.segments_x)
    dy = spec.height / float(spec.segments_y)
    vertex_index: dict[tuple[int, int], int] = {}
    position_list: list[tuple[float, float, float]] = []
    local_triangles: list[tuple[int, int, int]] = []

    def is_wall_cell(ix: int, iy: int) -> bool:
        center_x = (float(ix) + 0.5) * dx
        center_y = (float(iy) + 0.5) * dy
        return (
            center_y <= spec.wall_thickness
            or center_x <= spec.wall_thickness
            or center_x >= spec.width - spec.wall_thickness
        )

    def local_index(ix: int, iy: int) -> int:
        key = (ix, iy)
        if key not in vertex_index:
            vertex_index[key] = len(position_list)
            position_list.append(
                (
                    spec.origin[0] + dx * ix,
                    spec.origin[1] + dy * iy,
                    spec.origin[2],
                )
            )
        return vertex_index[key]

    for iy in range(spec.segments_y):
        for ix in range(spec.segments_x):
            if is_wall_cell(ix, iy):
                p00 = local_index(ix, iy)
                p10 = local_index(ix + 1, iy)
                p01 = local_index(ix, iy + 1)
                p11 = local_index(ix + 1, iy + 1)
                local_triangles.append((p00, p10, p11))
                local_triangles.append((p00, p11, p01))

    if not local_triangles:
        raise ValueError("triangular FEM cup produced no triangles")

    positions = _apply_asset_transform_to_positions(
        np.asarray(position_list, dtype=np.float32),
        spec.transform,
    )
    masses = np.zeros(len(positions), dtype=np.float64)

    lame_mu = spec.youngs_modulus / (2.0 * (1.0 + spec.poisson_ratio))
    lame_lambda = (
        spec.youngs_modulus
        * spec.poisson_ratio
        / ((1.0 + spec.poisson_ratio) * (1.0 - 2.0 * spec.poisson_ratio))
    )
    stiffness = np.array(
        [
            [lame_lambda + 2.0 * lame_mu, lame_lambda, 0.0],
            [lame_lambda, lame_lambda + 2.0 * lame_mu, 0.0],
            [0.0, 0.0, 2.0 * lame_mu],
        ],
        dtype=np.float64,
    )
    material_compliance = np.linalg.inv(stiffness)

    particle_a: list[int] = []
    particle_b: list[int] = []
    particle_c: list[int] = []
    rest_gradients: list[list[tuple[float, float]]] = []
    areas: list[float] = []
    compliances: list[list[list[float]]] = []
    damping_betas: list[float] = []

    for a, b, c in local_triangles:
        area, gradients = _triangle_area_and_rest_gradients(positions, a, b, c)
        if area <= 0.0:
            raise ValueError("triangular FEM cup triangles must have positive rest area")

        triangle_mass = spec.density * area * spec.thickness
        for local in (a, b, c):
            masses[local] += triangle_mass / 3.0

        particle_a.append(global_offset + a)
        particle_b.append(global_offset + b)
        particle_c.append(global_offset + c)
        rest_gradients.append(gradients)
        areas.append(area)
        compliances.append(
            (material_compliance / (area * spec.thickness)).astype(np.float32).tolist()
        )
        damping_betas.append(spec.damping_beta)

    inv_masses = np.zeros(len(positions), dtype=np.float32)
    if spec.motion.lower() == "dynamic":
        bottom_y = float(np.min(positions[:, 1]))
        for local, position in enumerate(positions):
            fixed = spec.fix_bottom and abs(float(position[1]) - bottom_y) <= 1.0e-6
            if not fixed:
                if masses[local] <= 0.0:
                    raise ValueError("triangular FEM cup vertex has zero lumped mass")
                inv_masses[local] = 1.0 / float(masses[local])

    colors = _color_triangles_greedy(particle_a, particle_b, particle_c)
    return (
        positions,
        inv_masses,
        TriangleStrainConstraintSpec(
            particle_a=particle_a,
            particle_b=particle_b,
            particle_c=particle_c,
            rest_gradients=rest_gradients,
            areas=areas,
            compliances=compliances,
            damping_betas=damping_betas,
            colors=colors,
        ),
    )


def _tetrahedral_fem_cup_3d_particles_and_constraints(
    spec: TetrahedralFemCup3DSpec,
    global_offset: int,
) -> tuple[np.ndarray, np.ndarray, TetrahedralStrainConstraintSpec]:
    dx = spec.width / float(spec.segments_x)
    dy = spec.height / float(spec.segments_y)
    dz = spec.depth / float(spec.segments_z)
    vertex_index: dict[tuple[int, int, int], int] = {}
    position_list: list[tuple[float, float, float]] = []
    local_tetrahedra: list[tuple[int, int, int, int]] = []

    def is_wall_cell(ix: int, iy: int, iz: int) -> bool:
        center_x = (float(ix) + 0.5) * dx
        center_y = (float(iy) + 0.5) * dy
        center_z = (float(iz) + 0.5) * dz
        return (
            center_y <= spec.wall_thickness
            or center_x <= spec.wall_thickness
            or center_x >= spec.width - spec.wall_thickness
            or center_z <= spec.wall_thickness
            or center_z >= spec.depth - spec.wall_thickness
        )

    def local_index(ix: int, iy: int, iz: int) -> int:
        key = (ix, iy, iz)
        if key not in vertex_index:
            vertex_index[key] = len(position_list)
            position_list.append(
                (
                    spec.origin[0] + dx * ix,
                    spec.origin[1] + dy * iy,
                    spec.origin[2] + dz * iz,
                )
            )
        return vertex_index[key]

    for iy in range(spec.segments_y):
        for iz in range(spec.segments_z):
            for ix in range(spec.segments_x):
                if is_wall_cell(ix, iy, iz):
                    p000 = local_index(ix, iy, iz)
                    p100 = local_index(ix + 1, iy, iz)
                    p010 = local_index(ix, iy + 1, iz)
                    p110 = local_index(ix + 1, iy + 1, iz)
                    p001 = local_index(ix, iy, iz + 1)
                    p101 = local_index(ix + 1, iy, iz + 1)
                    p011 = local_index(ix, iy + 1, iz + 1)
                    p111 = local_index(ix + 1, iy + 1, iz + 1)
                    local_tetrahedra.extend(
                        (
                            (p000, p100, p110, p111),
                            (p000, p110, p010, p111),
                            (p000, p010, p011, p111),
                            (p000, p011, p001, p111),
                            (p000, p001, p101, p111),
                            (p000, p101, p100, p111),
                        )
                    )

    if not local_tetrahedra:
        raise ValueError("tetrahedral FEM cup produced no tetrahedra")

    positions = np.asarray(position_list, dtype=np.float32)
    masses = np.zeros(len(positions), dtype=np.float64)

    lame_mu = spec.youngs_modulus / (2.0 * (1.0 + spec.poisson_ratio))
    lame_lambda = (
        spec.youngs_modulus
        * spec.poisson_ratio
        / ((1.0 + spec.poisson_ratio) * (1.0 - 2.0 * spec.poisson_ratio))
    )
    # The shear components in C are tensor strains E_ij rather than engineering
    # strains 2E_ij, so 0.5 * C^T K C uses 4mu on shear diagonals.
    stiffness = np.array(
        [
            [lame_lambda + 2.0 * lame_mu, lame_lambda, lame_lambda, 0.0, 0.0, 0.0],
            [lame_lambda, lame_lambda + 2.0 * lame_mu, lame_lambda, 0.0, 0.0, 0.0],
            [lame_lambda, lame_lambda, lame_lambda + 2.0 * lame_mu, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 4.0 * lame_mu, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 4.0 * lame_mu, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 4.0 * lame_mu],
        ],
        dtype=np.float64,
    )
    material_compliance = np.linalg.inv(stiffness)

    particle_a: list[int] = []
    particle_b: list[int] = []
    particle_c: list[int] = []
    particle_d: list[int] = []
    rest_gradients: list[list[tuple[float, float, float]]] = []
    volumes: list[float] = []
    compliances: list[list[list[float]]] = []
    damping_betas: list[float] = []

    for tetrahedron in local_tetrahedra:
        oriented, volume, gradients = _tetrahedron_volume_and_rest_gradients(
            positions,
            tetrahedron,
        )
        if volume <= 0.0:
            raise ValueError("tetrahedral FEM cup tetrahedra must have positive rest volume")
        a, b, c, d = oriented

        tetrahedron_mass = spec.density * volume
        for local in (a, b, c, d):
            masses[local] += tetrahedron_mass / 4.0

        particle_a.append(global_offset + a)
        particle_b.append(global_offset + b)
        particle_c.append(global_offset + c)
        particle_d.append(global_offset + d)
        rest_gradients.append(gradients)
        volumes.append(volume)
        compliances.append((material_compliance / volume).astype(np.float32).tolist())
        damping_betas.append(spec.damping_beta)

    inv_masses = np.zeros(len(positions), dtype=np.float32)
    bottom_y = spec.origin[1]
    for local, position in enumerate(positions):
        fixed = spec.fix_bottom and abs(float(position[1]) - bottom_y) <= 1.0e-6
        if not fixed:
            if masses[local] <= 0.0:
                raise ValueError("tetrahedral FEM cup vertex has zero lumped mass")
            inv_masses[local] = 1.0 / float(masses[local])

    colors = _color_tetrahedra_greedy(particle_a, particle_b, particle_c, particle_d)
    return (
        positions,
        inv_masses,
        TetrahedralStrainConstraintSpec(
            particle_a=particle_a,
            particle_b=particle_b,
            particle_c=particle_c,
            particle_d=particle_d,
            rest_gradients=rest_gradients,
            volumes=volumes,
            compliances=compliances,
            damping_betas=damping_betas,
            colors=colors,
        ),
    )


def _tetrahedron_volume_and_rest_gradients(
    positions: np.ndarray,
    tetrahedron: tuple[int, int, int, int],
) -> tuple[tuple[int, int, int, int], float, list[tuple[float, float, float]]]:
    a, b, c, d = tetrahedron
    pa = positions[a].astype(np.float64)
    pb = positions[b].astype(np.float64)
    pc = positions[c].astype(np.float64)
    pd = positions[d].astype(np.float64)
    rest_edges = np.column_stack((pb - pa, pc - pa, pd - pa))
    determinant = float(np.linalg.det(rest_edges))
    if determinant < 0.0:
        b, c = c, b
        pb = positions[b].astype(np.float64)
        pc = positions[c].astype(np.float64)
        rest_edges = np.column_stack((pb - pa, pc - pa, pd - pa))
        determinant = float(np.linalg.det(rest_edges))
    volume = determinant / 6.0
    inverse_edges = np.linalg.inv(rest_edges)
    grad_b = inverse_edges[0]
    grad_c = inverse_edges[1]
    grad_d = inverse_edges[2]
    grad_a = -grad_b - grad_c - grad_d
    return (
        (a, b, c, d),
        volume,
        [
            (float(grad_a[0]), float(grad_a[1]), float(grad_a[2])),
            (float(grad_b[0]), float(grad_b[1]), float(grad_b[2])),
            (float(grad_c[0]), float(grad_c[1]), float(grad_c[2])),
            (float(grad_d[0]), float(grad_d[1]), float(grad_d[2])),
        ],
    )


def _triangle_area_and_rest_gradients(
    positions: np.ndarray,
    a: int,
    b: int,
    c: int,
) -> tuple[float, list[tuple[float, float]]]:
    pa = positions[a, :2].astype(np.float64)
    pb = positions[b, :2].astype(np.float64)
    pc = positions[c, :2].astype(np.float64)
    rest_edges = np.array(
        [
            [pb[0] - pa[0], pc[0] - pa[0]],
            [pb[1] - pa[1], pc[1] - pa[1]],
        ],
        dtype=np.float64,
    )
    determinant = float(np.linalg.det(rest_edges))
    area = 0.5 * determinant
    inverse_edges = np.linalg.inv(rest_edges)
    grad_b = inverse_edges[0]
    grad_c = inverse_edges[1]
    grad_a = -grad_b - grad_c
    return (
        area,
        [
            (float(grad_a[0]), float(grad_a[1])),
            (float(grad_b[0]), float(grad_b[1])),
            (float(grad_c[0]), float(grad_c[1])),
        ],
    )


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


def _triangle_color_count(specs: tuple[TriangleStrainConstraintSpec, ...]) -> int:
    color_count = 1
    for spec in specs:
        if spec.colors is not None and len(spec.colors) > 0:
            color_count = max(color_count, max(spec.colors) + 1)
    return color_count


def _tetrahedral_color_count(specs: tuple[TetrahedralStrainConstraintSpec, ...]) -> int:
    color_count = 1
    for spec in specs:
        if spec.colors is not None and len(spec.colors) > 0:
            color_count = max(color_count, max(spec.colors) + 1)
    return color_count


def _color_triangles_greedy(
    particle_a: list[int],
    particle_b: list[int],
    particle_c: list[int],
) -> list[int]:
    incident_colors: dict[int, set[int]] = {}
    colors: list[int] = []
    for a, b, c in zip(particle_a, particle_b, particle_c):
        used = (
            incident_colors.get(a, set())
            | incident_colors.get(b, set())
            | incident_colors.get(c, set())
        )
        color = 0
        while color in used:
            color += 1
        colors.append(color)
        incident_colors.setdefault(a, set()).add(color)
        incident_colors.setdefault(b, set()).add(color)
        incident_colors.setdefault(c, set()).add(color)
    return colors


def _color_tetrahedra_greedy(
    particle_a: list[int],
    particle_b: list[int],
    particle_c: list[int],
    particle_d: list[int],
) -> list[int]:
    incident_colors: dict[int, set[int]] = {}
    colors: list[int] = []
    for a, b, c, d in zip(particle_a, particle_b, particle_c, particle_d):
        used = (
            incident_colors.get(a, set())
            | incident_colors.get(b, set())
            | incident_colors.get(c, set())
            | incident_colors.get(d, set())
        )
        color = 0
        while color in used:
            color += 1
        colors.append(color)
        incident_colors.setdefault(a, set()).add(color)
        incident_colors.setdefault(b, set()).add(color)
        incident_colors.setdefault(c, set()).add(color)
        incident_colors.setdefault(d, set()).add(color)
    return colors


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
