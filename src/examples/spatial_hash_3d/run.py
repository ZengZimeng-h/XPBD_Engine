"""Run a CUDA spatial hash neighbor-search smoke example."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from xpbd.core.runtime import init_taichi_cuda
from xpbd.render.ggui_particles import GGUIParticleRenderer, ParticleRenderConfig
if os.environ.get("XPBD_BACKEND", "").lower() == "warp":
    from warp_xpbd.collision.spatial_hash import SpatialHash3D
    from warp_xpbd.core.runtime import init_warp_cuda
    from warp_xpbd.core.state import SimulationState
else:
    from examples.common.particle_setup import setup_lattice_particles
    from xpbd.collision.spatial_hash import SpatialHash3D
    from xpbd.core.state import SimulationState


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=4)
    parser.add_argument("--ny", type=int, default=4)
    parser.add_argument("--nz", type=int, default=4)
    parser.add_argument("--spacing", type=float, default=0.1)
    parser.add_argument("--cell-size", type=float, default=0.15)
    parser.add_argument("--search-radius", type=float, default=0.175)
    parser.add_argument("--grid-x", type=int, default=8)
    parser.add_argument("--grid-y", type=int, default=8)
    parser.add_argument("--grid-z", type=int, default=8)
    parser.add_argument("--max-particles-per-cell", type=int, default=8)
    parser.add_argument("--max-neighbors", type=int, default=64)
    parser.add_argument("--show-window", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    init_taichi_cuda()

    if args.nx < 1 or args.ny < 1 or args.nz < 1:
        raise ValueError("lattice dimensions must be positive")
    if args.spacing <= 0.0:
        raise ValueError("--spacing must be positive")
    if args.cell_size <= 0.0:
        raise ValueError("--cell-size must be positive")
    if args.search_radius <= 0.0:
        raise ValueError("--search-radius must be positive")
    if args.max_particles_per_cell < 1:
        raise ValueError("--max-particles-per-cell must be positive")
    if args.max_neighbors < 1:
        raise ValueError("--max-neighbors must be positive")

    particle_count = args.nx * args.ny * args.nz
    if os.environ.get("XPBD_BACKEND", "").lower() == "warp":
        state = SimulationState(
            max_particles=particle_count,
            device=init_warp_cuda(),
        )
        positions = np.asarray(
            [
                (
                    0.25 + ix * args.spacing,
                    0.25 + iy * args.spacing,
                    0.25 + iz * args.spacing,
                )
                for iz in range(args.nz)
                for iy in range(args.ny)
                for ix in range(args.nx)
            ],
            dtype=np.float32,
        )
        state.upload_particles(
            positions,
            np.ones(particle_count, dtype=np.float32),
        )
    else:
        state = SimulationState(max_particles=particle_count)
        setup_lattice_particles(
            state,
            (args.nx, args.ny, args.nz),
            (0.25, 0.25, 0.25),
            args.spacing,
            1.0,
        )

    grid = SpatialHash3D(
        state=state,
        grid_shape=(args.grid_x, args.grid_y, args.grid_z),
        max_particles_per_cell=args.max_particles_per_cell,
        max_neighbors_per_particle=args.max_neighbors,
    )
    grid.clear()
    grid.build(0.0, 0.0, 0.0, args.cell_size)
    grid.find_neighbors(0.0, 0.0, 0.0, args.cell_size, args.search_radius)

    counts = grid.neighbor_counts.to_numpy()[: state.count()]
    min_neighbors = int(counts.min())
    max_neighbors = int(counts.max())
    avg_neighbors = float(counts.mean())

    if args.show_window:
        renderer = GGUIParticleRenderer(
            ParticleRenderConfig(
                title="Spatial Hash 3D",
                camera_position=(1.35, 1.15, 1.35),
                camera_lookat=(0.4, 0.4, 0.4),
                particle_radius=0.025,
                particle_color=(0.25, 0.75, 1.0),
            ),
            show_window=True,
        )
        try:
            renderer.render_particles(state.x, state.count())
        finally:
            renderer.destroy()

    print("example spatial_hash_3d")
    print("backend cuda")
    print(f"particles {state.count()}")
    print(f"grid_cells {args.grid_x * args.grid_y * args.grid_z}")
    print(f"min_neighbors {min_neighbors}")
    print(f"max_neighbors {max_neighbors}")
    print(f"avg_neighbors {avg_neighbors:.6f}")
    print(f"cell_overflows {grid.cell_overflows()}")
    print(f"neighbor_overflows {grid.neighbor_overflows()}")


if __name__ == "__main__":
    main()
