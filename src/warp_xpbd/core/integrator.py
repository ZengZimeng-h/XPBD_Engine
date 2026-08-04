"""Particle integration kernels for the NVIDIA Warp backend."""

import warp as wp

from warp_xpbd.core.state import SimulationState


@wp.kernel
def _predict_positions(
    x: wp.array(dtype=wp.vec3),
    x_prev: wp.array(dtype=wp.vec3),
    velocity: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=wp.float32),
    dt: wp.float32,
    gravity_y: wp.float32,
):
    i = wp.tid()
    x_prev[i] = x[i]
    if inv_mass[i] > 0.0:
        velocity[i] = velocity[i] + wp.vec3(0.0, gravity_y, 0.0) * dt
        x[i] = x[i] + velocity[i] * dt
    else:
        velocity[i] = wp.vec3(0.0)


@wp.kernel
def _update_velocities(
    x: wp.array(dtype=wp.vec3),
    x_prev: wp.array(dtype=wp.vec3),
    velocity: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=wp.float32),
    dt: wp.float32,
):
    i = wp.tid()
    if inv_mass[i] > 0.0:
        velocity[i] = (x[i] - x_prev[i]) / dt
    else:
        velocity[i] = wp.vec3(0.0)


class ParticleIntegrator:
    def __init__(self, state: SimulationState):
        self.state = state

    def predict_positions(self, dt: float, gravity_y: float) -> None:
        wp.launch(
            _predict_positions,
            dim=self.state.particle_count,
            inputs=[
                self.state.x,
                self.state.x_prev,
                self.state.v,
                self.state.inv_mass,
                dt,
                gravity_y,
            ],
            device=self.state.device,
        )

    def update_velocities(self, dt: float) -> None:
        wp.launch(
            _update_velocities,
            dim=self.state.particle_count,
            inputs=[
                self.state.x,
                self.state.x_prev,
                self.state.v,
                self.state.inv_mass,
                dt,
            ],
            device=self.state.device,
        )
