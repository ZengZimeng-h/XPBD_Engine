"""Reordered 3D uniform-grid neighbor traversal."""

import taichi as ti

from xpbd.core.state import SimulationState


@ti.data_oriented
class SpatialHash3D:
    """Uniform grid for CUDA particle neighbor queries.

    This follows the same engineering pattern used by Genesis' PBD solver:
    count particles per cell, compute each cell's contiguous range, then write
    particle indices into a globally reordered buffer. Constraint kernels
    traverse neighboring cell ranges directly, avoiding the previous fixed
    per-particle neighbor list that could overflow and silently drop pressure
    or contact pairs.
    """

    def __init__(
        self,
        state: SimulationState,
        grid_shape: tuple[int, int, int],
        max_particles_per_cell: int,
        max_neighbors_per_particle: int,
    ):
        self.state = state
        self.grid_x = int(grid_shape[0])
        self.grid_y = int(grid_shape[1])
        self.grid_z = int(grid_shape[2])
        self.cell_count_total = self.grid_x * self.grid_y * self.grid_z
        self.max_particles_per_cell = int(max_particles_per_cell)
        self.max_neighbors_per_particle = int(max_neighbors_per_particle)

        self.cell_sizes = ti.field(dtype=ti.i32, shape=self.cell_count_total)
        self.cell_starts = ti.field(dtype=ti.i32, shape=self.cell_count_total)
        self.cell_write_offsets = ti.field(dtype=ti.i32, shape=self.cell_count_total)
        self.reordered_indices = ti.field(dtype=ti.i32, shape=self.state.max_particles)
        self.reordered_count = ti.field(dtype=ti.i32, shape=())
        self.origin = ti.Vector.field(3, dtype=ti.f32, shape=())
        self.cell_size = ti.field(dtype=ti.f32, shape=())
        self.cell_overflow_count = ti.field(dtype=ti.i32, shape=())
        self.neighbor_overflow_count = ti.field(dtype=ti.i32, shape=())

    @ti.func
    def _cell_index(self, cx: ti.i32, cy: ti.i32, cz: ti.i32) -> ti.i32:
        return (cz * self.grid_y + cy) * self.grid_x + cx

    @ti.func
    def _is_valid_cell(self, cx: ti.i32, cy: ti.i32, cz: ti.i32) -> ti.i32:
        valid = 1
        if cx < 0 or cx >= self.grid_x:
            valid = 0
        if cy < 0 or cy >= self.grid_y:
            valid = 0
        if cz < 0 or cz >= self.grid_z:
            valid = 0
        return valid

    @ti.func
    def _cell_coord(
        self,
        position: ti.template(),
        origin: ti.template(),
        cell_size: ti.f32,
    ):
        rel = (position - origin) / cell_size
        cx = ti.cast(ti.floor(rel[0]), ti.i32)
        cy = ti.cast(ti.floor(rel[1]), ti.i32)
        cz = ti.cast(ti.floor(rel[2]), ti.i32)
        return cx, cy, cz

    @ti.kernel
    def clear(self):
        self.cell_overflow_count[None] = 0
        self.neighbor_overflow_count[None] = 0
        self.reordered_count[None] = 0

        for cell in range(self.cell_count_total):
            self.cell_sizes[cell] = 0
            self.cell_starts[cell] = 0
            self.cell_write_offsets[cell] = 0

        for i in range(self.state.max_particles):
            self.reordered_indices[i] = -1

    def build(self, origin_x: float, origin_y: float, origin_z: float, cell_size: float):
        self._store_query_params(origin_x, origin_y, origin_z, cell_size)
        self._count_cells(origin_x, origin_y, origin_z, cell_size)
        self._compute_cell_ranges()
        self._fill_reordered_indices(origin_x, origin_y, origin_z, cell_size)

    @ti.kernel
    def _store_query_params(
        self,
        origin_x: ti.f32,
        origin_y: ti.f32,
        origin_z: ti.f32,
        cell_size: ti.f32,
    ):
        self.origin[None] = ti.Vector([origin_x, origin_y, origin_z])
        self.cell_size[None] = cell_size

    @ti.kernel
    def _count_cells(self, origin_x: ti.f32, origin_y: ti.f32, origin_z: ti.f32, cell_size: ti.f32):
        origin = ti.Vector([origin_x, origin_y, origin_z])
        n = self.state.particle_count[None]

        for i in range(self.state.max_particles):
            if i < n:
                cx, cy, cz = self._cell_coord(self.state.x[i], origin, cell_size)
                if self._is_valid_cell(cx, cy, cz) == 1:
                    cell = self._cell_index(cx, cy, cz)
                    ti.atomic_add(self.cell_sizes[cell], 1)
                else:
                    ti.atomic_add(self.cell_overflow_count[None], 1)

    @ti.kernel
    def _compute_cell_ranges(self):
        for cell in range(self.cell_count_total):
            start = ti.atomic_add(self.reordered_count[None], self.cell_sizes[cell])
            self.cell_starts[cell] = start
            self.cell_write_offsets[cell] = start

    @ti.kernel
    def _fill_reordered_indices(
        self,
        origin_x: ti.f32,
        origin_y: ti.f32,
        origin_z: ti.f32,
        cell_size: ti.f32,
    ):
        origin = ti.Vector([origin_x, origin_y, origin_z])
        n = self.state.particle_count[None]

        for i in range(self.state.max_particles):
            if i < n:
                cx, cy, cz = self._cell_coord(self.state.x[i], origin, cell_size)
                if self._is_valid_cell(cx, cy, cz) == 1:
                    cell = self._cell_index(cx, cy, cz)
                    slot = ti.atomic_add(self.cell_write_offsets[cell], 1)
                    if slot < self.state.max_particles:
                        self.reordered_indices[slot] = i
                    else:
                        ti.atomic_add(self.cell_overflow_count[None], 1)

    @ti.kernel
    def find_neighbors(
        self,
        origin_x: ti.f32,
        origin_y: ti.f32,
        origin_z: ti.f32,
        cell_size: ti.f32,
        search_radius: ti.f32,
    ):
        # Kept as a no-op compatibility hook. Neighbors are no longer stored in
        # fixed per-particle arrays; density and pair-contact kernels traverse
        # neighboring reordered cell ranges directly.
        self.neighbor_overflow_count[None] = 0

    def cell_overflows(self) -> int:
        return int(self.cell_overflow_count[None])

    def neighbor_overflows(self) -> int:
        return int(self.neighbor_overflow_count[None])
