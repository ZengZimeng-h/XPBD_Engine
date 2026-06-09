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
        self.body_id = ti.field(dtype=ti.i32, shape=self.max_particles)
        self.density_support_scale = ti.field(dtype=ti.f32, shape=self.max_particles)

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
            self.body_id[i] = -1
            self.density_support_scale[i] = 0.0

    def count(self) -> int:
        return int(self.particle_count[None])
