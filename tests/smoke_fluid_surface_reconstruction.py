"""Smoke test for visual fluid surface reconstruction."""

from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from xpbd.render.fluid_surface import FluidSurfaceConfig, particles_to_mesh, reconstruct_fluid_surface


def main() -> None:
    positions = []
    for ix in range(3):
        for iy in range(3):
            for iz in range(3):
                positions.append((0.02 * ix, 0.02 * iy, 0.02 * iz))
    mesh = reconstruct_fluid_surface(
        np.asarray(positions, dtype=np.float32),
        len(positions),
        FluidSurfaceConfig(
            particle_radius=0.015,
            voxel_size=0.01,
            support_radius=0.035,
            recon_backend="splashsurf",
            iso_level=0.30,
            max_grid_cells=200_000,
            update_every=1,
        ),
    )
    assert mesh.vertex_count > 0
    assert mesh.face_count > 0
    assert np.all(np.isfinite(mesh.vertices))
    assert mesh.faces.min() >= 0
    assert mesh.faces.max() < mesh.vertex_count

    splashsurf_mesh = particles_to_mesh(
        np.asarray(positions, dtype=np.float32),
        radius=0.015,
        backend="splashsurf",
    )
    assert splashsurf_mesh.vertex_count > 0
    assert splashsurf_mesh.face_count > 0
    print("smoke_fluid_surface_reconstruction ok")


if __name__ == "__main__":
    main()
