"""Global particle state for XPBD simulations."""

import taichi as ti


@ti.data_oriented
class SimulationState:
    """Preallocated particle state stored in Taichi fields."""

    def __init__(self, max_particles: int):
        self.max_particles = int(max_particles)
        self.particle_count = ti.field(dtype=ti.i32, shape=())
        self.x = ti.Vector.field(3, dtype=ti.f32, shape=self.max_particles)
        self.x_prev = ti.Vector.field(3, dtype=ti.f32, shape=self.max_particles)
        self.v = ti.Vector.field(3, dtype=ti.f32, shape=self.max_particles)
        self.inv_mass = ti.field(dtype=ti.f32, shape=self.max_particles)
        self.phase = ti.field(dtype=ti.i32, shape=self.max_particles)

    @ti.kernel
    def clear(self):
        self.particle_count[None] = 0
        zero = ti.Vector([0.0, 0.0, 0.0])
        for i in range(self.max_particles):
            self.x[i] = zero
            self.x_prev[i] = zero
            self.v[i] = zero
            self.inv_mass[i] = 0.0
            self.phase[i] = 0

    @ti.kernel
    def initialize_chain(
        self,
        particle_count: ti.i32,
        start_x: ti.f32,
        start_y: ti.f32,
        start_z: ti.f32,
        spacing: ti.f32,
        particle_mass: ti.f32,
    ):
        count = particle_count
        if count < 0:
            count = 0
        if count > self.max_particles:
            count = self.max_particles

        self.particle_count[None] = count
        zero = ti.Vector([0.0, 0.0, 0.0])
        inv_m = 1.0 / particle_mass

        for i in range(self.max_particles):
            if i < count:
                pos = ti.Vector([start_x + spacing * i, start_y, start_z])
                self.x[i] = pos
                self.x_prev[i] = pos
                self.v[i] = zero
                self.inv_mass[i] = inv_m
                self.phase[i] = 0

                if i == 0:
                    self.inv_mass[i] = 0.0
            else:
                self.x[i] = zero
                self.x_prev[i] = zero
                self.v[i] = zero
                self.inv_mass[i] = 0.0
                self.phase[i] = 0

    @ti.kernel
    def initialize_lattice(
        self,
        nx: ti.i32,
        ny: ti.i32,
        nz: ti.i32,
        origin_x: ti.f32,
        origin_y: ti.f32,
        origin_z: ti.f32,
        spacing: ti.f32,
        particle_mass: ti.f32,
    ):
        count = nx * ny * nz
        if count < 0:
            count = 0
        if count > self.max_particles:
            count = self.max_particles

        self.particle_count[None] = count
        zero = ti.Vector([0.0, 0.0, 0.0])
        inv_m = 1.0 / particle_mass

        for i in range(self.max_particles):
            if i < count:
                ix = i % nx
                iy = (i // nx) % ny
                iz = i // (nx * ny)
                pos = ti.Vector(
                    [
                        origin_x + spacing * ix,
                        origin_y + spacing * iy,
                        origin_z + spacing * iz,
                    ]
                )
                self.x[i] = pos
                self.x_prev[i] = pos
                self.v[i] = zero
                self.inv_mass[i] = inv_m
                self.phase[i] = 0
            else:
                self.x[i] = zero
                self.x_prev[i] = zero
                self.v[i] = zero
                self.inv_mass[i] = 0.0
                self.phase[i] = 0

    @ti.kernel
    def initialize_segment(
        self,
        p0_x: ti.f32,
        p0_y: ti.f32,
        p0_z: ti.f32,
        p1_x: ti.f32,
        p1_y: ti.f32,
        p1_z: ti.f32,
        particle_mass: ti.f32,
        fix_first: ti.i32,
    ):
        self.particle_count[None] = 2
        zero = ti.Vector([0.0, 0.0, 0.0])
        p0 = ti.Vector([p0_x, p0_y, p0_z])
        p1 = ti.Vector([p1_x, p1_y, p1_z])
        inv_m = 1.0 / particle_mass

        for i in range(self.max_particles):
            self.x[i] = zero
            self.x_prev[i] = zero
            self.v[i] = zero
            self.inv_mass[i] = 0.0
            self.phase[i] = 0

        self.x[0] = p0
        self.x_prev[0] = p0
        self.v[0] = zero
        self.inv_mass[0] = inv_m
        if fix_first != 0:
            self.inv_mass[0] = 0.0

        self.x[1] = p1
        self.x_prev[1] = p1
        self.v[1] = zero
        self.inv_mass[1] = inv_m

    def count(self) -> int:
        return int(self.particle_count[None])
