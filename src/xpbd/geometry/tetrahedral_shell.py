"""Tetrahedral shell generation from triangle mesh assets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh

from xpbd.geometry.mesh_sampling import apply_transform
from xpbd.scene.specs import AssetTransform


@dataclass(frozen=True)
class TetrahedralShellMesh:
    """A voxel-shell tetrahedralization in world coordinates."""

    positions: np.ndarray
    tetrahedra: list[tuple[int, int, int, int]]


def tetrahedralize_mesh_surface_shell(
    path: str | Path,
    *,
    voxel_pitch: float,
    transform: AssetTransform,
) -> TetrahedralShellMesh:
    """Voxelize a mesh surface and split each occupied voxel into tetrahedra.

    This creates a peeled shell: only cells intersecting the asset surface are
    kept. It intentionally does not fill the mesh volume, which keeps hollow
    assets such as cups available as thin tetrahedral FEM shells.
    """

    if voxel_pitch <= 0.0:
        raise ValueError("voxel_pitch must be positive")

    mesh = _load_mesh(path)
    mesh = _scaled_mesh(mesh, transform.scale)
    voxels = mesh.voxelized(pitch=voxel_pitch)
    centers = np.asarray(voxels.points, dtype=np.float64)
    if len(centers) == 0:
        raise ValueError(f"mesh shell voxelization produced no cells: {path}")

    positions, tetrahedra = _voxel_centers_to_tetrahedra(centers, voxel_pitch)
    positions = apply_transform(positions.astype(np.float32), transform)
    return TetrahedralShellMesh(
        positions=positions.astype(np.float32),
        tetrahedra=tetrahedra,
    )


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


def _voxel_centers_to_tetrahedra(
    centers: np.ndarray,
    pitch: float,
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    half = 0.5 * pitch
    offsets = (
        (-half, -half, -half),
        (half, -half, -half),
        (-half, half, -half),
        (half, half, -half),
        (-half, -half, half),
        (half, -half, half),
        (-half, half, half),
        (half, half, half),
    )
    corner_to_index: dict[tuple[int, int, int], int] = {}
    positions: list[tuple[float, float, float]] = []
    tetrahedra: list[tuple[int, int, int, int]] = []

    def corner_index(corner: np.ndarray) -> int:
        key = tuple(np.round((corner / pitch) * 2.0).astype(np.int64).tolist())
        if key not in corner_to_index:
            corner_to_index[key] = len(positions)
            positions.append((float(corner[0]), float(corner[1]), float(corner[2])))
        return corner_to_index[key]

    for center in centers:
        local = [corner_index(center + np.asarray(offset, dtype=np.float64)) for offset in offsets]
        p000, p100, p010, p110, p001, p101, p011, p111 = local
        tetrahedra.extend(
            (
                (p000, p100, p110, p111),
                (p000, p110, p010, p111),
                (p000, p010, p011, p111),
                (p000, p011, p001, p111),
                (p000, p001, p101, p111),
                (p000, p101, p100, p111),
            )
        )

    return np.asarray(positions, dtype=np.float32), tetrahedra
