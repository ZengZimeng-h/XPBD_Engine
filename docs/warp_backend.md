# NVIDIA Warp Backend

## Scope

The Warp port is additive: `src/xpbd` remains the Taichi implementation and
`src/warp_xpbd` contains CUDA-only Warp equivalents. Both backends currently
share the same XPBD distance-constraint equations and graph-color scheduling,
but do not share device arrays.

Current coverage:

| Area | Warp status |
| --- | --- |
| Explicit CUDA runtime with no CPU fallback | Implemented |
| Particle state | Implemented |
| Semi-implicit prediction and velocity update | Implemented |
| Compliant/damped distance constraints | Implemented |
| Graph-colored parallel Gauss-Seidel scheduling | Implemented |
| Core XPBD step loop | Implemented |
| Chain example and Taichi parity test | Implemented |
| Primitive and pair contact | Implemented |
| Warp HashGrid and fluid density constraints | Implemented |
| Shape matching, triangle and tetrahedron strain | Implemented |
| Generic multi-constraint simulation stepper | Implemented |
| Public Scene/spec API and NumPy topology builders | Implemented |
| Kinematic asset, box, and soft-frame controllers | Implemented |
| Off-screen particle video recording | Implemented |
| Existing example launcher | Implemented |
| GGUI synchronized render adapter | Implemented |
| Genesis-style and reconstructed-surface NumPy readback | Implemented |

## Design Equivalence

Each color is launched as a separate Warp kernel. Constraints in one color do
not share particles, so CUDA threads can update particle positions without
atomics. Sequential color launches preserve the existing backend's
parallel-Gauss-Seidel adaptation of the XPBD update:

```text
alpha_tilde = compliance / dt^2
delta_lambda = (-C - alpha_tilde * lambda - gamma * grad_C_dot_delta_x) /
               ((1 + gamma) * sum_i(w_i * |grad_i C|^2) + alpha_tilde)
x_i += w_i * grad_i_C * delta_lambda
lambda += delta_lambda
```

Warp CUDA launches are asynchronous. Host-side readback methods and the
example's final `solver.synchronize()` form explicit synchronization points.

## Fluid-Solid Contact

The analytic box supplies non-penetration constraints, while fixed particles
sampled over its six faces participate in the density sum as the solid term in
UPP equation 27. Collision pressure is not used as a substitute for contact:
the analytic halfspaces still prevent tunneling.

All active box planes are emitted. Their deltas are atomically accumulated and
applied once per particle using UPP constraint averaging. This handles corners
and overlapping colliders without concurrent position writes; a single-plane
hard contact projects exactly in one iteration.

## Migration Order

The existing NumPy mesh parsing, sampling, shell generation, Genesis-style
rendering, and surface reconstruction utilities are shared because they are
backend-independent. `run_warp.py` switches existing Scene-based examples
without duplicating their setup code. The GGUI adapter is intentionally
render-only: synchronized position snapshots may cross to Taichi, but
simulation state and constraint solving remain Warp-native.

Automated alignment checks cover public symbol/method signatures,
single-constraint triangle/tetra projections, and whole-scene free-fall,
distance, triangle FEM, tetrahedron FEM, fluid-density, and contact runs.
