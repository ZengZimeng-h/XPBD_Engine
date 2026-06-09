"""Genesis-style visual fluid surface reconstruction from particles.

Genesis separates particle-based fluid simulation from visual modes such as
``particle`` and ``recon``. This module follows that idea for rendering only:
the XPBD solver still advances particles, while this CPU-side helper builds a
temporary visual mesh for display.

The primary path mirrors Genesis' renderer:

    particles_to_mesh(positions, radius, backend=surface.recon_backend)

Genesis defaults to the ``splashsurf`` backend and falls back to ``openvdb``
for per-particle radii. This project keeps the same backend string shape and
uses ``pysplashsurf`` when available. A local ``metaball`` backend remains as a
controlled rendering fallback for platforms without Genesis' native meshing
dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FluidSurfaceConfig:
    """Parameters for visual-only particle-to-surface reconstruction."""

    particle_radius: float
    voxel_size: float
    support_radius: float
    recon_backend: str = "splashsurf"
    iso_level: float = 0.35
    padding: float = 0.0
    max_grid_cells: int = 600_000
    update_every: int = 3


@dataclass(frozen=True)
class FluidSurfaceMesh:
    """Triangle mesh reconstructed from particle positions."""

    vertices: np.ndarray
    faces: np.ndarray

    @property
    def vertex_count(self) -> int:
        return int(len(self.vertices))

    @property
    def face_count(self) -> int:
        return int(len(self.faces))


class FluidSurfaceReconstructor:
    """Build and cache a metaball surface for particle fluids."""

    def __init__(self, config: FluidSurfaceConfig):
        if config.particle_radius <= 0.0:
            raise ValueError("fluid surface particle_radius must be positive")
        if len(config.recon_backend.strip()) == 0:
            raise ValueError("fluid surface recon_backend must be non-empty")
        if config.voxel_size <= 0.0:
            raise ValueError("fluid surface voxel_size must be positive")
        if config.support_radius <= 0.0:
            raise ValueError("fluid surface support_radius must be positive")
        if config.iso_level <= 0.0:
            raise ValueError("fluid surface iso_level must be positive")
        if config.max_grid_cells <= 0:
            raise ValueError("fluid surface max_grid_cells must be positive")
        if config.update_every <= 0:
            raise ValueError("fluid surface update_every must be positive")
        self.config = config
        self._cached_mesh = empty_surface_mesh()
        self._last_frame = -1

    def reconstruct_if_needed(
        self,
        centers,
        particle_count: int,
        frame_index: int,
    ) -> FluidSurfaceMesh:
        if self._last_frame < 0 or frame_index - self._last_frame >= self.config.update_every:
            self._cached_mesh = reconstruct_fluid_surface(centers, particle_count, self.config)
            self._last_frame = frame_index
        return self._cached_mesh


def empty_surface_mesh() -> FluidSurfaceMesh:
    return FluidSurfaceMesh(
        vertices=np.zeros((0, 3), dtype=np.float32),
        faces=np.zeros((0, 3), dtype=np.int32),
    )


def reconstruct_fluid_surface(
    centers,
    particle_count: int,
    config: FluidSurfaceConfig,
) -> FluidSurfaceMesh:
    positions = _positions_to_numpy(centers, particle_count)
    if len(positions) == 0:
        return empty_surface_mesh()

    backend = config.recon_backend.lower()
    if "metaball" not in backend:
        try:
            return particles_to_mesh(positions, config.particle_radius, backend)
        except RuntimeError:
            # Rendering fallback only. Genesis' native backends are not always
            # available on Windows, so keep the window usable while preserving
            # the same high-level recon data flow.
            if "splashsurf" not in backend and "openvdb" not in backend:
                raise

    return _particles_to_metaball_mesh(positions, config)


def particles_to_mesh(
    positions,
    radius: float,
    backend: str = "splashsurf",
) -> FluidSurfaceMesh:
    """Reconstruct particles into a visual mesh using Genesis-style backends."""

    positions_np = _positions_to_numpy(positions, len(positions))
    if len(positions_np) == 0:
        return empty_surface_mesh()
    if radius <= 0.0:
        raise ValueError("particle mesh reconstruction radius must be positive")

    backend_lower = backend.lower()
    args_dict = _parse_genesis_backend_args(backend_lower)
    if "splashsurf" in backend_lower:
        return _particles_to_splashsurf_mesh(positions_np, float(radius), args_dict)
    if "openvdb" in backend_lower:
        return _particles_to_openvdb_mesh(positions_np, float(radius), args_dict)
    if "metaball" in backend_lower:
        radius_scale = float(args_dict.get("rscale", 2.6))
        voxel_scale = float(args_dict.get("vscale", 0.6))
        iso_level = float(args_dict.get("isovalue", 0.35))
        return _particles_to_metaball_mesh(
            positions_np,
            FluidSurfaceConfig(
                particle_radius=float(radius),
                recon_backend="metaball",
                voxel_size=float(radius) * voxel_scale,
                support_radius=float(radius) * radius_scale,
                iso_level=iso_level,
            ),
        )
    raise RuntimeError(f"Unsupported fluid recon backend: {backend}")


def _particles_to_splashsurf_mesh(
    positions: np.ndarray,
    radius: float,
    args_dict: dict[str, float],
) -> FluidSurfaceMesh:
    try:
        import pysplashsurf
    except ImportError as exc:
        raise RuntimeError(
            "Fluid recon backend 'splashsurf' requires pysplashsurf. Install it "
            "in the taichi_xpbd environment with: python -m pip install pysplashsurf"
        ) from exc

    mesh_with_data, _ = pysplashsurf.reconstruction_pipeline(
        positions,
        particle_radius=radius * float(args_dict.get("rscale", 1.0)),
        smoothing_length=2.0,
        cube_size=0.8,
        iso_surface_threshold=0.6,
        mesh_smoothing_weights=True,
        mesh_smoothing_iters=int(args_dict.get("smooth", 25)),
        normals_smoothing_iters=10,
        mesh_cleanup=True,
        compute_normals=True,
        multi_threading=True,
    )
    vertices = np.asarray(mesh_with_data.mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh_with_data.mesh.triangles, dtype=np.int32)
    return FluidSurfaceMesh(
        vertices=np.ascontiguousarray(vertices, dtype=np.float32),
        faces=np.ascontiguousarray(faces, dtype=np.int32),
    )


def _particles_to_openvdb_mesh(
    positions: np.ndarray,
    radius: float,
    args_dict: dict[str, float],
) -> FluidSurfaceMesh:
    try:
        import ParticleMesherPy
    except ImportError as exc:
        raise RuntimeError(
            "Fluid recon backend 'openvdb' requires Genesis' ParticleMesherPy "
            "native dependency, which is not available in the current environment."
        ) from exc

    radius_scale = float(args_dict.get("rscale", 2.0))
    reconstructor = ParticleMesherPy.MeshConstructor(
        ParticleMesherPy.MeshConstructorConfig(
            particle_radius=radius * radius_scale,
            voxel_scale=float(args_dict.get("vscale", 1.0)),
            isovalue=float(args_dict.get("isovalue", 0.0)),
            adaptivity=float(args_dict.get("adaptivity", 0.01)),
        )
    )
    mesh = reconstructor.construct(positions=positions, radii=np.array([]))
    vertices = np.asarray(mesh.vertices.reshape([-1, 3]), dtype=np.float32)
    faces = np.asarray(mesh.triangles.reshape([-1, 3]), dtype=np.int32)
    return FluidSurfaceMesh(
        vertices=np.ascontiguousarray(vertices, dtype=np.float32),
        faces=np.ascontiguousarray(faces, dtype=np.int32),
    )


def _particles_to_metaball_mesh(
    positions: np.ndarray,
    config: FluidSurfaceConfig,
) -> FluidSurfaceMesh:
    voxel_size, origin, grid_shape = _grid_for_positions(positions, config)
    field = np.zeros(grid_shape, dtype=np.float32)
    offsets, weights = _metaball_offsets(voxel_size, config.support_radius)
    if len(offsets) == 0:
        return empty_surface_mesh()

    center_indices = np.rint((positions - origin[None, :]) / voxel_size).astype(np.int32)
    max_index = np.asarray(grid_shape, dtype=np.int32) - 1
    for center in center_indices:
        indices = center[None, :] + offsets
        valid = np.all((indices >= 0) & (indices <= max_index[None, :]), axis=1)
        if np.any(valid):
            valid_indices = indices[valid]
            np.add.at(
                field,
                (
                    valid_indices[:, 0],
                    valid_indices[:, 1],
                    valid_indices[:, 2],
                ),
                weights[valid],
            )

    if float(field.max()) <= config.iso_level:
        return empty_surface_mesh()

    marching_cubes = _import_marching_cubes()
    vertices, faces, _normals, _values = marching_cubes(
        field,
        level=config.iso_level,
        spacing=(voxel_size, voxel_size, voxel_size),
    )
    vertices = vertices.astype(np.float32) + origin[None, :]
    return FluidSurfaceMesh(
        vertices=np.ascontiguousarray(vertices, dtype=np.float32),
        faces=np.ascontiguousarray(faces.astype(np.int32), dtype=np.int32),
    )


def _parse_genesis_backend_args(backend: str) -> dict[str, float]:
    args_dict: dict[str, float] = {}
    args_list = backend.split("-")
    if len(args_list) >= 2:
        args_dict["rscale"] = float(args_list[1])
        args_list = args_list[2:]
        if len(args_list) % 2 != 0:
            raise RuntimeError(f"Invalid Genesis recon backend string: {backend}")
        for i in range(0, len(args_list), 2):
            args_dict[args_list[i]] = float(args_list[i + 1])
    return args_dict


def _positions_to_numpy(centers, particle_count: int) -> np.ndarray:
    count = max(0, int(particle_count))
    if hasattr(centers, "to_numpy"):
        data = centers.to_numpy()
    else:
        data = np.asarray(centers)
    if data.ndim != 2 or data.shape[1] != 3:
        raise ValueError(f"fluid positions must have shape (n, 3), got {data.shape}")
    return np.ascontiguousarray(data[:count], dtype=np.float32)


def _grid_for_positions(
    positions: np.ndarray,
    config: FluidSurfaceConfig,
) -> tuple[float, np.ndarray, tuple[int, int, int]]:
    padding = max(config.padding, config.support_radius + config.voxel_size)
    lower = positions.min(axis=0) - padding
    upper = positions.max(axis=0) + padding
    extent = np.maximum(upper - lower, config.voxel_size)
    voxel_size = float(config.voxel_size)
    shape = np.ceil(extent / voxel_size).astype(np.int32) + 1
    cells = int(shape[0]) * int(shape[1]) * int(shape[2])
    if cells > config.max_grid_cells:
        scale = (float(cells) / float(config.max_grid_cells)) ** (1.0 / 3.0)
        voxel_size *= scale
        shape = np.ceil(extent / voxel_size).astype(np.int32) + 1
    shape = np.maximum(shape, 2)
    return voxel_size, lower.astype(np.float32), (int(shape[0]), int(shape[1]), int(shape[2]))


def _metaball_offsets(voxel_size: float, support_radius: float) -> tuple[np.ndarray, np.ndarray]:
    radius_cells = int(np.ceil(support_radius / voxel_size))
    offsets = []
    weights = []
    support2 = support_radius * support_radius
    for ix in range(-radius_cells, radius_cells + 1):
        for iy in range(-radius_cells, radius_cells + 1):
            for iz in range(-radius_cells, radius_cells + 1):
                d2 = (ix * voxel_size) ** 2 + (iy * voxel_size) ** 2 + (iz * voxel_size) ** 2
                if d2 <= support2:
                    q = 1.0 - d2 / support2
                    offsets.append((ix, iy, iz))
                    weights.append(q * q * q)
    return (
        np.ascontiguousarray(offsets, dtype=np.int32),
        np.ascontiguousarray(weights, dtype=np.float32),
    )


def _import_marching_cubes():
    try:
        from skimage.measure import marching_cubes
    except ImportError as exc:
        raise RuntimeError(
            "Fluid surface reconstruction requires scikit-image. Install it in "
            "the taichi_xpbd environment with: python -m pip install scikit-image"
        ) from exc
    return marching_cubes
