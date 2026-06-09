"""Lightweight scene specs for XPBD-only simulations."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from xpbd.core.config import SolverConfig


Vec3 = tuple[float, float, float]
GridShape = tuple[int, int, int]


@dataclass(frozen=True)
class ParticleRange:
    """A contiguous particle span inside the global SimulationState."""

    start: int
    count: int

    @property
    def stop(self) -> int:
        return self.start + self.count


@dataclass
class EntityHandle:
    """Build-time handle returned by Scene add methods."""

    name: str
    range: ParticleRange | None = None


@dataclass(frozen=True)
class AssetTransform:
    """Initial transform and optional kinematic velocities for mesh assets."""

    translation: Vec3 = (0.0, 0.0, 0.0)
    rotation_euler: Vec3 = (0.0, 0.0, 0.0)
    scale: float | Vec3 = 1.0
    linear_velocity: Vec3 = (0.0, 0.0, 0.0)
    angular_velocity: Vec3 = (0.0, 0.0, 0.0)
    rotation_min_euler: Vec3 | None = None
    rotation_max_euler: Vec3 | None = None


@dataclass
class ColliderHandle:
    """Build-time handle returned by Scene collider add methods."""

    name: str
    index: int | None = None


@dataclass(frozen=True)
class SceneConfig:
    """Scene-level configuration for the single XPBD simulation."""

    solver: SolverConfig = field(default_factory=SolverConfig)
    grid_shape: GridShape = (8, 8, 8)
    max_particles_per_cell: int = 16
    max_neighbors_per_particle: int = 96
    max_particle_pair_contacts: int = 65536
    grid_origin: Vec3 = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class ParticleLatticeSpec:
    """Generic lattice of particles used by examples and validation scenes."""

    shape: GridShape
    origin: Vec3
    spacing: float
    particle_mass: float
    phase: int = 0


@dataclass(frozen=True)
class FluidBlockSpec:
    """Generic particle fluid block, not tied to water or any scene object."""

    shape: GridShape
    origin: Vec3
    spacing: float
    particle_mass: float
    particle_radius: float
    kernel_radius: float
    density_compliance: float
    rest_density: float | None = None
    density_sor: float = 0.2
    density_damping_beta: float = 0.0
    artificial_pressure_k: float = 0.0
    artificial_pressure_delta_q: float = 0.1
    phase: int = 1


@dataclass(frozen=True)
class ElasticBoxSpec:
    """Procedural open-top elastic shell made from particles and constraints."""

    min_corner: Vec3
    max_corner: Vec3
    spacing: float
    particle_mass: float
    stretch_compliance: float
    bend_compliance: float
    stretch_damping_beta: float = 0.0
    bend_damping_beta: float = 0.0
    phase: int = 2
    fix_bottom: bool = True


@dataclass(frozen=True)
class CantileverBeamSpec:
    """Procedural 2D triangular FEM cantilever beam."""

    origin: Vec3
    length: float
    height: float
    segments_x: int
    segments_y: int
    thickness: float
    density: float
    youngs_modulus: float
    poisson_ratio: float
    damping_beta: float = 0.0
    phase: int = 2
    fix_left: bool = True


@dataclass(frozen=True)
class TriangularFemCup2DSpec:
    """Procedural 2D open cup made from triangular FEM strain constraints."""

    origin: Vec3
    width: float
    height: float
    wall_thickness: float
    segments_x: int
    segments_y: int
    thickness: float
    density: float
    youngs_modulus: float
    poisson_ratio: float
    damping_beta: float = 0.0
    phase: int = 2
    fix_bottom: bool = True
    motion: str = "dynamic"
    frame_control: str = "free"
    transform: AssetTransform = field(default_factory=AssetTransform)


@dataclass(frozen=True)
class TetrahedralFemCup3DSpec:
    """Procedural 3D open cup made from tetrahedral FEM strain constraints."""

    origin: Vec3
    width: float
    height: float
    depth: float
    wall_thickness: float
    segments_x: int
    segments_y: int
    segments_z: int
    density: float
    youngs_modulus: float
    poisson_ratio: float
    damping_beta: float = 0.0
    phase: int = 2
    fix_bottom: bool = True


@dataclass(frozen=True)
class TetrahedralCantileverBeamSpec:
    """Procedural 3D tetrahedral FEM cantilever beam."""

    origin: Vec3
    length: float
    height: float
    depth: float
    segments_x: int
    segments_y: int
    segments_z: int
    density: float
    youngs_modulus: float
    poisson_ratio: float
    damping_beta: float = 0.0
    phase: int = 2
    fix_left: bool = True


@dataclass(frozen=True)
class TetrahedralShellAssetSpec:
    """Mesh asset converted to a peeled tetrahedral FEM shell."""

    path: str | Path
    voxel_pitch: float
    density: float
    youngs_modulus: float
    poisson_ratio: float
    damping_beta: float = 0.0
    phase: int = 2
    fix_bottom: bool = True
    transform: AssetTransform = field(default_factory=AssetTransform)


@dataclass(frozen=True)
class TriangularShellAssetSpec:
    """Mesh asset converted to a single-layer triangular FEM shell."""

    path: str | Path
    cluster_pitch: float
    thickness: float
    density: float
    youngs_modulus: float
    poisson_ratio: float
    damping_beta: float = 0.0
    bending_compliance: float = 0.0
    bending_damping_beta: float = 0.0
    max_edge_length: float = 0.0
    phase: int = 2
    fix_bottom: bool = True
    motion: str = "dynamic"
    frame_control: str = "free"
    transform: AssetTransform = field(default_factory=AssetTransform)


@dataclass(frozen=True)
class ShapeMatchingAssetSpec:
    """Mesh asset sampled to particles and constrained by UPP shape matching."""

    path: str | Path
    sampling_mode: str
    spacing: float
    particle_mass: float
    particle_radius: float
    phase: int = 2
    motion: str = "dynamic"
    transform: AssetTransform = field(default_factory=AssetTransform)
    shape_matching_stiffness: float = 1.0
    participates_in_fluid_density: bool = False
    frame_control: str = "free"


@dataclass(frozen=True)
class StaticBoxColliderSpec:
    """Axis-aligned static inner box collider."""

    min_corner: Vec3
    max_corner: Vec3
    particle_radius: float
    compliance: float = 0.0
    damping_beta: float = 0.0


@dataclass
class KinematicTransform:
    """Minimal transform state for kinematic scene objects."""

    translation: Vec3 = (0.0, 0.0, 0.0)
    linear_velocity: Vec3 = (0.0, 0.0, 0.0)

    def advance(self, dt: float) -> None:
        self.translation = (
            self.translation[0] + self.linear_velocity[0] * dt,
            self.translation[1] + self.linear_velocity[1] * dt,
            self.translation[2] + self.linear_velocity[2] * dt,
        )


@dataclass(frozen=True)
class KinematicBoxColliderSpec:
    """Axis-aligned box collider driven by a kinematic transform."""

    min_corner: Vec3
    max_corner: Vec3
    particle_radius: float
    compliance: float = 0.0
    damping_beta: float = 0.0
    linear_velocity: Vec3 = (0.0, 0.0, 0.0)


@dataclass
class BoxColliderState:
    """Runtime collider state consumed by contact generation."""

    local_min_corner: Vec3
    local_max_corner: Vec3
    particle_radius: float
    compliance: float
    damping_beta: float = 0.0
    transform: KinematicTransform = field(default_factory=KinematicTransform)

    @property
    def min_corner(self) -> Vec3:
        return (
            self.local_min_corner[0] + self.transform.translation[0],
            self.local_min_corner[1] + self.transform.translation[1],
            self.local_min_corner[2] + self.transform.translation[2],
        )

    @property
    def max_corner(self) -> Vec3:
        return (
            self.local_max_corner[0] + self.transform.translation[0],
            self.local_max_corner[1] + self.transform.translation[1],
            self.local_max_corner[2] + self.transform.translation[2],
        )


@dataclass(frozen=True)
class DistanceConstraintSpec:
    """Global-index distance constraints uploaded during Scene.build()."""

    particle_i: Sequence[int]
    particle_j: Sequence[int]
    rest_lengths: Sequence[float]
    compliances: Sequence[float]
    damping_betas: Sequence[float] | None = None
    colors: Sequence[int] | None = None


@dataclass(frozen=True)
class ParticlePairContactSpec:
    """Phase-filtered particle-pair contact parameters."""

    phase_a: int
    phase_b: int
    radius_a: float
    radius_b: float
    compliance: float = 0.0
    damping_beta: float = 0.0
    ignore_same_body: bool = True


@dataclass(frozen=True)
class ShapeMatchingConstraintSpec:
    """One shape-matching group over a contiguous particle range."""

    particle_range: ParticleRange
    stiffness: float


@dataclass(frozen=True)
class TriangleStrainConstraintSpec:
    """Global-index triangular FEM strain constraints uploaded by Scene."""

    particle_a: Sequence[int]
    particle_b: Sequence[int]
    particle_c: Sequence[int]
    rest_gradients: Sequence[Sequence[tuple[float, float]]]
    areas: Sequence[float]
    compliances: Sequence[Sequence[Sequence[float]]]
    damping_betas: Sequence[float] | None = None
    colors: Sequence[int] | None = None


@dataclass(frozen=True)
class TetrahedralStrainConstraintSpec:
    """Global-index tetrahedral FEM strain constraints uploaded by Scene."""

    particle_a: Sequence[int]
    particle_b: Sequence[int]
    particle_c: Sequence[int]
    particle_d: Sequence[int]
    rest_gradients: Sequence[Sequence[Vec3]]
    volumes: Sequence[float]
    compliances: Sequence[Sequence[Sequence[float]]]
    damping_betas: Sequence[float] | None = None
    colors: Sequence[int] | None = None


@dataclass(frozen=True)
class FluidDensitySupportSpec:
    """Solid/boundary phase contribution to fluid density estimation."""

    phase: int
    particle_mass: float
    sampling_scale: float = 1.0


@dataclass(frozen=True)
class FluidParams:
    """Runtime scalar parameters for the single density-constraint solve."""

    particle_mass: float
    kernel_radius: float
    density_compliance: float
    density_sor: float
    density_damping_beta: float
    artificial_pressure_k: float
    artificial_pressure_delta_q: float
    phase: int
    rest_density: float
    particle_ranges: tuple[ParticleRange, ...]
    solid_phase: int = -1
    solid_particle_mass: float = 0.0
    solid_density_scale: float = 0.0
