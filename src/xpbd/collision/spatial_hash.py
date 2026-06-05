"""Fixed-capacity 3D uniform grid neighbor search."""

import taichi as ti

from xpbd.core.state import SimulationState


@ti.data_oriented
class SpatialHash3D:
    """Uniform grid for CUDA particle neighbor queries.

    The implementation uses fixed-capacity cell and neighbor buffers so the
    data layout remains explicit and GPU-friendly. Overflows are counted and
    reported to the caller instead of silently growing dynamic structures.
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

        self.cell_counts = ti.field(dtype=ti.i32, shape=self.cell_count_total)
        self.cell_particles = ti.field(
            dtype=ti.i32,
            shape=(self.cell_count_total, self.max_particles_per_cell),
        )
        self.neighbor_counts = ti.field(
            dtype=ti.i32,
            shape=self.state.max_particles,
        )
        self.neighbors = ti.field(
            dtype=ti.i32,
            shape=(self.state.max_particles, self.max_neighbors_per_particle),
        )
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

        for cell in range(self.cell_count_total):
            self.cell_counts[cell] = 0
            for slot in range(self.max_particles_per_cell):
                self.cell_particles[cell, slot] = -1

        for i in range(self.state.max_particles):
            self.neighbor_counts[i] = 0
            for slot in range(self.max_neighbors_per_particle):
                self.neighbors[i, slot] = -1

    @ti.kernel
    def build(self, origin_x: ti.f32, origin_y: ti.f32, origin_z: ti.f32, cell_size: ti.f32):
        origin = ti.Vector([origin_x, origin_y, origin_z])
        n = self.state.particle_count[None]

        for i in range(self.state.max_particles):
            if i < n:
                cx, cy, cz = self._cell_coord(self.state.x[i], origin, cell_size)
                if self._is_valid_cell(cx, cy, cz) == 1:
                    cell = self._cell_index(cx, cy, cz)
                    slot = ti.atomic_add(self.cell_counts[cell], 1)
                    if slot < self.max_particles_per_cell:
                        self.cell_particles[cell, slot] = i
                    else:
                        ti.atomic_add(self.cell_overflow_count[None], 1)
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
        origin = ti.Vector([origin_x, origin_y, origin_z])
        n = self.state.particle_count[None]
        radius2 = search_radius * search_radius

        for i in range(self.state.max_particles):
            if i < n:
                count = 0
                cx, cy, cz = self._cell_coord(self.state.x[i], origin, cell_size)

                for dz in range(-1, 2):
                    for dy in range(-1, 2):
                        for dx in range(-1, 2):
                            nx = cx + dx
                            ny = cy + dy
                            nz = cz + dz
                            if self._is_valid_cell(nx, ny, nz) == 1:
                                cell = self._cell_index(nx, ny, nz)
                                cell_count = self.cell_counts[cell]
                                if cell_count > self.max_particles_per_cell:
                                    cell_count = self.max_particles_per_cell

                                for slot in range(self.max_particles_per_cell):
                                    if slot < cell_count:
                                        j = self.cell_particles[cell, slot]
                                        if j >= 0 and j != i:
                                            delta = self.state.x[i] - self.state.x[j]
                                            distance2 = delta.dot(delta)
                                            if distance2 <= radius2:
                                                if count < self.max_neighbors_per_particle:
                                                    self.neighbors[i, count] = j
                                                    count += 1
                                                else:
                                                    ti.atomic_add(
                                                        self.neighbor_overflow_count[None],
                                                        1,
                                                    )

                self.neighbor_counts[i] = count

            else:
                self.neighbor_counts[i] = 0

    def cell_overflows(self) -> int:
        return int(self.cell_overflow_count[None])

    def neighbor_overflows(self) -> int:
        return int(self.neighbor_overflow_count[None])

