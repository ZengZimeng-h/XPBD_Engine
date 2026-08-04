"""Warp runtime for the same public Scene/spec assembly API as Taichi."""

from __future__ import annotations

import numpy as np

from xpbd.scene.scene import (
    Scene as TaichiScene,
    _distance_color_count,
    _tetrahedral_color_count,
    _triangle_color_count,
)
from warp_xpbd.collision.pair_contact import ParticlePairContactGenerator
from warp_xpbd.collision.primitive import BoxContactGenerator
from warp_xpbd.collision.spatial_hash import SpatialHash3D
from warp_xpbd.constraints.contact import ContactConstraints
from warp_xpbd.constraints.density import FluidDensityConstraints
from warp_xpbd.constraints.distance import DistanceConstraints
from warp_xpbd.constraints.pair_contact import ParticlePairContactConstraints
from warp_xpbd.constraints.shape_matching import ShapeMatchingConstraints
from warp_xpbd.constraints.tetra_strain import TetrahedralStrainConstraints
from warp_xpbd.constraints.triangle_strain import TriangleStrainConstraints
from warp_xpbd.core.runtime import init_warp_cuda
from warp_xpbd.core.state import SimulationState
from warp_xpbd.scene.controllers import (
    KinematicAssetController,
    SoftBodyFrameController,
)
from warp_xpbd.scene.simulation import XPBDSimulation


def _concat(specs: tuple, name: str, dtype: np.dtype) -> np.ndarray:
    return np.concatenate(
        [np.asarray(getattr(spec, name), dtype=dtype) for spec in specs]
    )


class Scene(TaichiScene):
    """Drop-in Scene facade whose simulation arrays and kernels use Warp."""

    backend = "warp"

    def __init__(self, config=None):
        super().__init__(config)
        self.device = init_warp_cuda()

    def _upload_state(
        self, positions, inv_masses, phases, body_ids, density_support_scales
    ) -> SimulationState:
        state = SimulationState(len(positions), self.device)
        state.upload_particles(
            positions, inv_masses, phases, body_ids, density_support_scales
        )
        return state

    def _build_distance_constraints(self, state, generated_specs):
        specs = tuple(self._distance_specs) + generated_specs
        if not specs:
            return None
        count = sum(len(spec.particle_i) for spec in specs)
        if count == 0:
            return None
        color_count = _distance_color_count(specs)
        colors = np.concatenate(
            [
                np.asarray(spec.colors, np.int32)
                if spec.colors is not None
                else np.arange(len(spec.particle_i), dtype=np.int32) % color_count
                for spec in specs
            ]
        )
        damping = np.concatenate(
            [
                np.asarray(spec.damping_betas, np.float32)
                if spec.damping_betas is not None
                else np.zeros(len(spec.particle_i), np.float32)
                for spec in specs
            ]
        )
        constraints = DistanceConstraints(count, state, color_count=color_count)
        constraints.upload(
            _concat(specs, "particle_i", np.int32),
            _concat(specs, "particle_j", np.int32),
            _concat(specs, "rest_lengths", np.float32),
            _concat(specs, "compliances", np.float32),
            colors,
            damping,
        )
        return constraints

    def _build_triangle_strain_constraints(self, state, specs):
        if not specs:
            return None
        count = sum(len(spec.particle_a) for spec in specs)
        color_count = _triangle_color_count(specs)
        constraints = TriangleStrainConstraints(count, state, color_count)
        colors = np.concatenate(
            [
                np.asarray(spec.colors, np.int32)
                if spec.colors is not None
                else np.zeros(len(spec.particle_a), np.int32)
                for spec in specs
            ]
        )
        damping = np.concatenate(
            [
                np.asarray(spec.damping_betas, np.float32)
                if spec.damping_betas is not None
                else np.zeros(len(spec.particle_a), np.float32)
                for spec in specs
            ]
        )
        constraints.upload(
            _concat(specs, "particle_a", np.int32),
            _concat(specs, "particle_b", np.int32),
            _concat(specs, "particle_c", np.int32),
            _concat(specs, "areas", np.float32),
            _concat(specs, "rest_gradients", np.float32),
            _concat(specs, "compliances", np.float32),
            colors,
            damping,
        )
        return constraints

    def _build_tetrahedral_strain_constraints(self, state, specs):
        if not specs:
            return None
        count = sum(len(spec.particle_a) for spec in specs)
        color_count = _tetrahedral_color_count(specs)
        constraints = TetrahedralStrainConstraints(count, state, color_count)
        colors = np.concatenate(
            [
                np.asarray(spec.colors, np.int32)
                if spec.colors is not None
                else np.zeros(len(spec.particle_a), np.int32)
                for spec in specs
            ]
        )
        damping = np.concatenate(
            [
                np.asarray(spec.damping_betas, np.float32)
                if spec.damping_betas is not None
                else np.zeros(len(spec.particle_a), np.float32)
                for spec in specs
            ]
        )
        constraints.upload(
            _concat(specs, "particle_a", np.int32),
            _concat(specs, "particle_b", np.int32),
            _concat(specs, "particle_c", np.int32),
            _concat(specs, "particle_d", np.int32),
            _concat(specs, "volumes", np.float32),
            _concat(specs, "rest_gradients", np.float32),
            _concat(specs, "compliances", np.float32),
            colors,
            damping,
        )
        return constraints

    def _build_shape_matching_constraints(self, state, specs, rest_positions):
        if not specs:
            return None
        constraints = ShapeMatchingConstraints(
            max_groups=len(specs),
            max_particles_per_group=max(s.particle_range.count for s in specs),
            state=state,
        )
        starts = np.array([s.particle_range.start for s in specs], np.int32)
        counts = np.array([s.particle_range.count for s in specs], np.int32)
        stiffness = np.array([s.stiffness for s in specs], np.float32)
        rest_local = np.zeros_like(rest_positions)
        for spec in specs:
            r = spec.particle_range
            group = rest_positions[r.start : r.stop]
            rest_local[r.start : r.stop] = group - group.mean(axis=0)
        constraints.upload(starts, counts, stiffness, rest_local)
        return constraints

    def _build_kinematic_asset_controllers(self, state, assets):
        return [
            KinematicAssetController(
                state=state,
                particle_range=particle_range,
                local_positions=local_positions,
                transform=transform,
            )
            for particle_range, local_positions, transform in assets
        ]

    def _build_soft_body_frame_controllers(self, state, assets):
        return [
            SoftBodyFrameController(
                state=state,
                particle_range=particle_range,
                local_positions=local_positions,
                transform=transform,
                lock_translation=mode.lower() in ("center_fixed", "fixed_frame"),
                lock_rotation=mode.lower() == "fixed_frame",
            )
            for particle_range, local_positions, transform, mode in assets
        ]

    def _build_contacts(self, state, collider_count):
        if collider_count == 0:
            return None
        return ContactConstraints(state.max_particles * collider_count * 6, state)

    def build(self) -> None:
        self._require_unbuilt()
        self._validate_specs()
        (
            positions, inv_masses, phases, body_ids, density_support_scales,
            fluid_ranges, distance_specs, triangle_specs, tetra_specs,
            shape_specs, kinematic_assets, frame_assets,
        ) = self._build_particle_arrays()
        self.state = self._upload_state(
            positions, inv_masses, phases, body_ids, density_support_scales
        )
        distance = self._build_distance_constraints(self.state, distance_specs)
        triangle = self._build_triangle_strain_constraints(self.state, triangle_specs)
        tetra = self._build_tetrahedral_strain_constraints(self.state, tetra_specs)
        shape = self._build_shape_matching_constraints(
            self.state, shape_specs, positions
        )
        box_colliders, controllers = self._build_box_colliders()
        post_predict = self._build_kinematic_asset_controllers(
            self.state, kinematic_assets
        )
        frame_controllers = self._build_soft_body_frame_controllers(
            self.state, frame_assets
        )
        contacts = self._build_contacts(self.state, len(box_colliders))
        contact_generator = (
            BoxContactGenerator(self.state, contacts) if contacts else None
        )
        grid = density = fluid_params = pair_contacts = pair_generator = None
        if self._fluid_specs or self._particle_pair_contact_specs:
            grid = SpatialHash3D(
                self.state,
                self.config.grid_shape,
                self.config.max_particles_per_cell,
                self.config.max_neighbors_per_particle,
            )
        if self._fluid_specs:
            density = FluidDensityConstraints(self.state, grid)
            fluid_params = self._build_fluid_params(grid, density, fluid_ranges)
        if self._particle_pair_contact_specs:
            pair_contacts = ParticlePairContactConstraints(
                self.config.max_particle_pair_contacts, self.state
            )
            pair_generator = ParticlePairContactGenerator(
                self.state, grid, pair_contacts
            )
        self.simulation = XPBDSimulation(
            state=self.state,
            config=self.config.solver,
            distance_constraints=distance,
            triangle_strain_constraints=triangle,
            tetrahedral_strain_constraints=tetra,
            shape_matching_constraints=shape,
            grid=grid,
            density=density,
            fluid_params=fluid_params,
            contacts=contacts,
            contact_generator=contact_generator,
            pair_contacts=pair_contacts,
            pair_contact_generator=pair_generator,
            particle_pair_contact_specs=tuple(self._particle_pair_contact_specs),
            box_colliders=tuple(box_colliders),
            controllers=tuple(controllers),
            post_predict_controllers=tuple(post_predict) + tuple(frame_controllers),
            post_solve_controllers=tuple(frame_controllers),
            grid_origin=self.config.grid_origin,
            neighbor_search_radius=self._neighbor_search_radius(),
        )
        self._built = True

    def density_error_stats(self) -> dict[str, float]:
        self._require_built()
        if self.simulation.density is None or self.simulation.fluid_params is None:
            return {key: 0.0 for key in (
                "avg_density", "avg_density_error", "max_density_error",
                "avg_density_violation", "max_density_violation",
            )}
        self.compute_densities()
        p = self.simulation.fluid_params
        values = self.simulation.density.density.numpy()
        fluid = np.concatenate(
            [values[r.start : r.stop] for r in p.particle_ranges]
        )
        ratio = fluid / p.rest_density - 1.0
        return {
            "avg_density": float(fluid.mean()),
            "avg_density_error": float(np.abs(ratio).mean()),
            "max_density_error": float(np.abs(ratio).max()),
            "avg_density_violation": float(np.maximum(ratio, 0.0).mean()),
            "max_density_violation": float(np.maximum(ratio, 0.0).max()),
        }
