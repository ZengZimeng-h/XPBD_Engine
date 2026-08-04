"""NVIDIA Warp hash-grid neighbor acceleration."""

from __future__ import annotations

import warp as wp

from warp_xpbd.core.state import SimulationState


@wp.kernel
def _count_neighbors(
    grid: wp.uint64,
    positions: wp.array(dtype=wp.vec3),
    counts: wp.array(dtype=wp.int32),
    radius: wp.float32,
    max_neighbors: wp.int32,
):
    i = wp.tid()
    count = int(0)
    query = wp.hash_grid_query(grid, positions[i], radius)
    for j in query:
        if j != i and wp.length_sq(positions[i] - positions[j]) <= radius * radius:
            if max_neighbors <= 0 or count < max_neighbors:
                count += 1
    counts[i] = count


class SpatialHash3D:
    """Compatibility wrapper around Warp's native CUDA ``HashGrid``.

    Warp's grid owns its reordered cell storage and grows it for the uploaded
    point array. This replaces the Taichi backend's explicit count/scan/reorder
    buffers while preserving the same candidate-neighbor traversal semantics.
    """

    def __init__(
        self,
        state: SimulationState,
        grid_shape: tuple[int, int, int],
        max_particles_per_cell: int = 0,
        max_neighbors_per_particle: int = 0,
    ):
        if min(grid_shape) < 1:
            raise ValueError("grid dimensions must be positive")
        self.state = state
        self.grid_shape = tuple(int(v) for v in grid_shape)
        self.max_particles_per_cell = int(max_particles_per_cell)
        self.max_neighbors_per_particle = int(max_neighbors_per_particle)
        self.grid = wp.HashGrid(*self.grid_shape, device=state.device)
        self.origin = (0.0, 0.0, 0.0)
        self.cell_size = 1.0
        self.search_radius = 1.0
        self.neighbor_counts = wp.zeros(
            state.max_particles,
            dtype=wp.int32,
            device=state.device,
        )

    @property
    def id(self) -> wp.uint64:
        return self.grid.id

    def clear(self) -> None:
        # HashGrid.build() replaces all cell contents.
        pass

    def build(
        self, origin_x: float, origin_y: float, origin_z: float, cell_size: float
    ) -> None:
        if cell_size <= 0.0:
            raise ValueError("cell_size must be positive")
        self.origin = (float(origin_x), float(origin_y), float(origin_z))
        self.cell_size = float(cell_size)
        self.grid.build(self.state.x, self.cell_size)

    def find_neighbors(
        self,
        origin_x: float,
        origin_y: float,
        origin_z: float,
        cell_size: float,
        search_radius: float,
    ) -> None:
        self.search_radius = float(search_radius)
        wp.launch(
            _count_neighbors,
            dim=self.state.particle_count,
            inputs=[
                self.grid.id,
                self.state.x,
                self.neighbor_counts,
                self.search_radius,
                self.max_neighbors_per_particle,
            ],
            device=self.state.device,
        )

    def cell_overflows(self) -> int:
        return 0

    def neighbor_overflows(self) -> int:
        return 0
