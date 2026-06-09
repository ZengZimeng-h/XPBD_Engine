"""Mesh asset loading and particle sampling.

Unified Particle Physics Sec. 5 creates particle rigid bodies from a solid
voxelization of closed triangle meshes. The ``solid`` mode below follows that
route through trimesh voxelization. The ``surface`` mode is a controlled
engineering approximation for open or thin assets such as cups: it samples the
triangle surface and deduplicates points on a spacing-sized grid, producing the
same particle interface for shape matching, fluid density support, and contact.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import trimesh

from xpbd.geometry.transforms import rotation_matrix_xyz

if TYPE_CHECKING:
    from xpbd.scene.specs import AssetTransform

Vec3 = tuple[float, float, float]


@dataclass(frozen=True)
class MeshParticleSamples:
    """Particle samples in asset-local and transformed world coordinates."""

    local_positions: np.ndarray
    world_positions: np.ndarray

    @property
    def count(self) -> int:
        return int(len(self.world_positions))


@dataclass(frozen=True)
class TriangleMeshData:
    """Triangle mesh vertices and faces for visual rendering."""

    vertices: np.ndarray
    faces: np.ndarray

    @property
    def vertex_count(self) -> int:
        return int(len(self.vertices))

    @property
    def face_count(self) -> int:
        return int(len(self.faces))


def sample_mesh_particles(
    path: str | Path,
    *,
    sampling_mode: str,
    spacing: float,
    transform: AssetTransform,
) -> MeshParticleSamples:
    """Load a mesh asset and sample it to particles."""

    if spacing <= 0.0:
        raise ValueError("asset spacing must be positive")

    mesh = _load_mesh(path)
    mesh = _scaled_mesh(mesh, transform.scale)

    mode = sampling_mode.lower()
    if mode == "solid":
        local_positions = _solid_samples(mesh, spacing)
    elif mode == "surface":
        local_positions = _surface_samples(mesh, spacing)
    else:
        raise ValueError("asset sampling_mode must be 'solid' or 'surface'")

    if len(local_positions) == 0:
        raise ValueError(f"asset sampling produced no particles: {path}")

    world_positions = apply_transform(local_positions, transform)
    return MeshParticleSamples(
        local_positions=local_positions.astype(np.float32),
        world_positions=world_positions.astype(np.float32),
    )


def load_mesh_triangles(
    path: str | Path,
    *,
    transform: AssetTransform,
) -> TriangleMeshData:
    """Load a mesh asset as transformed render triangles."""

    mesh = _load_mesh(path)
    mesh = _scaled_mesh(mesh, transform.scale)
    local_vertices = np.asarray(mesh.vertices, dtype=np.float32)
    world_vertices = apply_transform(local_vertices, transform)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    return TriangleMeshData(
        vertices=np.ascontiguousarray(world_vertices, dtype=np.float32),
        faces=np.ascontiguousarray(faces, dtype=np.int32),
    )


def apply_transform(points: np.ndarray, transform: AssetTransform) -> np.ndarray:
    """Apply XYZ Euler rotation and translation to local points."""

    rotation = rotation_matrix_xyz(transform.rotation_euler)
    translation = np.asarray(transform.translation, dtype=np.float32)
    return points @ rotation.T + translation[None, :]


def _load_mesh(path: str | Path) -> trimesh.Trimesh:
    loaded = trimesh.load(Path(path), process=False)
    if isinstance(loaded, trimesh.Scene):
        mesh = loaded.dump(concatenate=True)
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded
    else:
        raise ValueError(f"unsupported mesh asset type: {type(loaded).__name__}")

    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError("mesh scene did not contain triangle geometry")
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError("mesh asset must contain vertices and faces")
    return mesh


def _scaled_mesh(mesh: trimesh.Trimesh, scale: float | Vec3) -> trimesh.Trimesh:
    result = mesh.copy()
    scale_vec = _scale_vector(scale)
    result.vertices = np.asarray(result.vertices, dtype=np.float64) * scale_vec[None, :]
    return result


def _scale_vector(scale: float | Vec3) -> np.ndarray:
    if isinstance(scale, tuple):
        if len(scale) != 3:
            raise ValueError("asset transform scale tuple must have three components")
        values = np.asarray(scale, dtype=np.float64)
    else:
        values = np.full(3, float(scale), dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("asset transform scale must be finite")
    if np.any(values <= 0.0):
        raise ValueError("asset transform scale must be positive")
    return values


def _solid_samples(mesh: trimesh.Trimesh, spacing: float) -> np.ndarray:
    if not mesh.is_watertight:
        raise ValueError("solid asset sampling requires a watertight mesh")
    voxels = mesh.voxelized(pitch=spacing).fill()
    return np.asarray(voxels.points, dtype=np.float32)


def _surface_samples(mesh: trimesh.Trimesh, spacing: float) -> np.ndarray:
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    chunks: list[np.ndarray] = []

    for face in faces:
        tri = vertices[face]
        max_edge = max(
            np.linalg.norm(tri[0] - tri[1]),
            np.linalg.norm(tri[1] - tri[2]),
            np.linalg.norm(tri[2] - tri[0]),
        )
        steps = max(1, int(np.ceil(max_edge / spacing)))
        face_points = []
        inv_steps = 1.0 / float(steps)
        for ia in range(steps + 1):
            for ib in range(steps + 1 - ia):
                a = ia * inv_steps
                b = ib * inv_steps
                c = 1.0 - a - b
                face_points.append(a * tri[0] + b * tri[1] + c * tri[2])
        chunks.append(np.asarray(face_points, dtype=np.float64))

    points = np.concatenate(chunks, axis=0)
    keys = np.round(points / spacing).astype(np.int64)
    _, unique_indices = np.unique(keys, axis=0, return_index=True)
    unique_indices.sort()
    return points[unique_indices].astype(np.float32)
