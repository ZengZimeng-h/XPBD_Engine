"""Single-layer triangular shell generation from mesh assets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import warnings

import numpy as np
import trimesh

from xpbd.geometry.mesh_sampling import apply_transform
from xpbd.scene.specs import AssetTransform


@dataclass(frozen=True)
class TriangularShellMesh:
    """A surface triangle mesh in world coordinates."""

    positions: np.ndarray
    faces: np.ndarray


def triangular_shell_from_mesh(
    path: str | Path,
    *,
    transform: AssetTransform,
    cluster_pitch: float = 0.0,
    max_edge_length: float = 0.0,
) -> TriangularShellMesh:
    """Load a mesh asset as a single-layer triangle shell.

    ``cluster_pitch`` optionally merges nearby vertices and removes degenerate
    faces. This keeps dense visual assets affordable as XPBD shell meshes
    without depending on external mesh simplification packages.

    ``max_edge_length`` optionally subdivides long triangle edges after
    clustering. Unlike clustering, this is an actual mesh-size bound: every
    output triangle edge is shorter than the requested length up to floating
    point tolerance.
    """

    mesh = _load_mesh(path)
    mesh = _scaled_mesh(mesh, transform.scale)
    positions = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)

    if cluster_pitch > 0.0:
        positions, faces = _cluster_vertices(positions, faces, cluster_pitch)
    if max_edge_length > 0.0:
        positions, faces = _subdivide_to_max_edge(positions, faces, max_edge_length)
    if len(positions) == 0 or len(faces) == 0:
        raise ValueError(f"triangular shell asset produced no triangles: {path}")

    positions = apply_transform(positions, transform)
    return TriangularShellMesh(
        positions=positions.astype(np.float32),
        faces=faces.astype(np.int32),
    )


def _load_mesh(path: str | Path) -> trimesh.Trimesh:
    loaded = trimesh.load(Path(path), process=False)
    if isinstance(loaded, trimesh.Scene):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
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


def _scaled_mesh(mesh: trimesh.Trimesh, scale: float | tuple[float, float, float]) -> trimesh.Trimesh:
    result = mesh.copy()
    if isinstance(scale, tuple):
        scale_vec = np.asarray(scale, dtype=np.float64)
    else:
        scale_vec = np.full(3, float(scale), dtype=np.float64)
    if scale_vec.shape != (3,):
        raise ValueError("asset transform scale tuple must have three components")
    if not np.all(np.isfinite(scale_vec)) or np.any(scale_vec <= 0.0):
        raise ValueError("asset transform scale must be positive and finite")
    result.vertices = np.asarray(result.vertices, dtype=np.float64) * scale_vec[None, :]
    return result


def _cluster_vertices(
    positions: np.ndarray,
    faces: np.ndarray,
    cluster_pitch: float,
) -> tuple[np.ndarray, np.ndarray]:
    if cluster_pitch <= 0.0:
        raise ValueError("cluster_pitch must be positive")

    keys = np.round(positions.astype(np.float64) / float(cluster_pitch)).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    counts = np.bincount(inverse)
    merged = np.zeros((len(counts), 3), dtype=np.float64)
    np.add.at(merged, inverse, positions.astype(np.float64))
    merged /= counts[:, None]

    remapped_faces = inverse[faces]
    nondegenerate = (
        (remapped_faces[:, 0] != remapped_faces[:, 1])
        & (remapped_faces[:, 1] != remapped_faces[:, 2])
        & (remapped_faces[:, 2] != remapped_faces[:, 0])
    )
    remapped_faces = remapped_faces[nondegenerate]

    sorted_faces = np.sort(remapped_faces, axis=1)
    _, unique_indices = np.unique(sorted_faces, axis=0, return_index=True)
    unique_indices.sort()
    remapped_faces = remapped_faces[unique_indices]
    used = np.unique(remapped_faces.reshape(-1))
    compact = np.full(len(merged), -1, dtype=np.int64)
    compact[used] = np.arange(len(used), dtype=np.int64)
    return (
        merged[used].astype(np.float32),
        compact[remapped_faces].astype(np.int32),
    )


def _subdivide_to_max_edge(
    positions: np.ndarray,
    faces: np.ndarray,
    max_edge_length: float,
) -> tuple[np.ndarray, np.ndarray]:
    if max_edge_length <= 0.0:
        raise ValueError("max_edge_length must be positive")

    vertices, subdivided_faces = trimesh.remesh.subdivide_to_size(
        positions.astype(np.float64),
        faces.astype(np.int64),
        max_edge=float(max_edge_length),
        max_iter=10,
    )
    return _merge_duplicate_vertices(
        vertices.astype(np.float64),
        subdivided_faces.astype(np.int64),
    )


def _merge_duplicate_vertices(
    positions: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    rounded = np.round(positions.astype(np.float64), decimals=10)
    _, inverse = np.unique(rounded, axis=0, return_inverse=True)
    counts = np.bincount(inverse)
    merged = np.zeros((len(counts), 3), dtype=np.float64)
    np.add.at(merged, inverse, positions.astype(np.float64))
    merged /= counts[:, None]

    remapped_faces = inverse[faces]
    nondegenerate = (
        (remapped_faces[:, 0] != remapped_faces[:, 1])
        & (remapped_faces[:, 1] != remapped_faces[:, 2])
        & (remapped_faces[:, 2] != remapped_faces[:, 0])
    )
    remapped_faces = remapped_faces[nondegenerate]

    sorted_faces = np.sort(remapped_faces, axis=1)
    _, unique_indices = np.unique(sorted_faces, axis=0, return_index=True)
    unique_indices.sort()
    remapped_faces = remapped_faces[unique_indices]
    used = np.unique(remapped_faces.reshape(-1))
    compact = np.full(len(merged), -1, dtype=np.int64)
    compact[used] = np.arange(len(used), dtype=np.int64)
    return (
        merged[used].astype(np.float32),
        compact[remapped_faces].astype(np.int32),
    )
