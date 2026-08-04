# Taichi XPBD

CUDA-first XPBD simulation experiments in Taichi.

The current implementation is Milestone 1: a reusable XPBD baseline with a 3D particle chain solved by compliant distance constraints. Fluid, contact, spatial hash, and pouring scenes are planned but not implemented yet.

## Environment

The project targets:

```text
Taichi 1.7.4
Python 3.11
Backend: CUDA
```

Main simulation entry points must initialize Taichi with CUDA and disable silent CPU fallback:

```python
ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
```

## Verify CUDA Taichi

```powershell
python verify_taichi.py
```

Expected output includes:

```text
[Taichi] Starting on arch=cuda
taichi_arch cuda
kernel_result [0, 1, 4, 9]
```

## NVIDIA Warp Backend

An initial CUDA-only NVIDIA Warp port lives in `src/warp_xpbd`. It mirrors the
core particle state, semi-implicit integrator, graph-colored compliant distance
constraints, and XPBD solver loop. The existing Taichi backend remains
unchanged.

Install and verify the pinned Warp runtime in the project environment:

```powershell
C:\Users\11597\miniconda3\Scripts\conda.exe run -n taichi_xpbd python -m pip install -r requirements-warp.txt
C:\Users\11597\miniconda3\Scripts\conda.exe run -n taichi_xpbd python verify_warp.py
```

Run the Warp chain example and smoke test:

```powershell
C:\Users\11597\miniconda3\Scripts\conda.exe run -n taichi_xpbd python src\examples\warp_xpbd_chain_3d\run.py
C:\Users\11597\miniconda3\Scripts\conda.exe run -n taichi_xpbd python tests\smoke_warp_xpbd_chain.py
C:\Users\11597\miniconda3\Scripts\conda.exe run -n taichi_xpbd python tests\smoke_warp_taichi_parity.py
C:\Users\11597\miniconda3\Scripts\conda.exe run -n taichi_xpbd python tests\smoke_warp_fluid_box.py
C:\Users\11597\miniconda3\Scripts\conda.exe run -n taichi_xpbd python src\examples\warp_fluid_box_3d\run.py --steps 240 --record outputs\warp_fluid_box.mp4
```

Existing Scene-based examples can run unchanged through the Warp backend:

```powershell
C:\Users\11597\miniconda3\Scripts\conda.exe run -n taichi_xpbd python run_warp.py src\examples\tetrahedral_cantilever_beam_3d\run.py --quality preview
```

`run_warp.py` preserves the original example arguments and scene construction.
For interactive rendering, simulation remains in native Warp CUDA arrays and a
render-only adapter synchronizes positions into the existing Taichi GGUI layer.

The Warp port covers every current constraint family, the public Scene/spec
API, controllers, existing Scene-based example launching, GGUI/Genesis-style
render data adapters, and off-screen MP4 recording.
See `docs/warp_backend.md` for the coverage matrix and migration order.

## Run The XPBD Chain Example

```powershell
python src\examples\xpbd_chain_3d\run.py
```

Run a softer chain:

```powershell
python src\examples\xpbd_chain_3d\run.py --compliance 1e-3
```

The first particle is fixed, the remaining particles are advanced under gravity, and XPBD distance constraints keep neighboring particles close to their rest spacing.

## Compare Against Free-Fall Analytics

```powershell
python src\examples\free_fall_3d\run.py
```

This compares one CUDA particle under gravity with both the continuous free-fall solution and the discrete semi-implicit Euler solution used by the integrator.

```powershell
python tests\smoke_free_fall.py
```

## Compare Elastic Static Extension

```powershell
python src\examples\elastic_static_3d\run.py
```

This compares a fixed-anchor compliant XPBD distance constraint under gravity with the Hooke-law static extension `extension = compliance * mass * |gravity|`.

```powershell
python tests\smoke_elastic_static.py
```

## Smoke Test

```powershell
python tests\smoke_xpbd_chain.py
```

The smoke test checks:

- CUDA backend is used.
- Particle and constraint counts are correct.
- Distance errors are finite.
- A soft compliance run produces a larger distance error than a stiff compliance run.

## Run The Spatial Hash Example

```powershell
python src\examples\spatial_hash_3d\run.py
```

Expected output includes CUDA backend, neighbor statistics, and zero overflows for the default 4x4x4 lattice.

Spatial hash smoke test:

```powershell
python tests\smoke_spatial_hash.py
```

## Run The Fluid Box Example

```powershell
python src\examples\fluid_box_3d\run.py
```

This example is the first XPBD/PBF fluid milestone. It uses the CUDA spatial hash to solve unilateral density constraints for a small particle block inside a hard box. The density violation metrics correspond to the paper constraint `rho / rho_0 - 1 <= 0`; absolute density error also includes under-density at free surfaces.

Fluid box smoke test:

```powershell
python tests\smoke_fluid_box.py
```

## Run The Contact Box Example

```powershell
python src\examples\contact_box_3d\run.py
```

This validates the generic XPBD particle-halfspace contact constraint generated from a static box.

```powershell
python tests\smoke_contact_box.py
```

## GPU Particle Rendering

```powershell
python src\examples\particle_viewer_3d\run.py --save-image outputs\renders\particle_viewer_3d.png
```

This uses Taichi GGUI to render `SimulationState.x` directly as particles on the GPU through `scene.particles`.

Smoke test:

```powershell
python tests\smoke_particle_viewer.py
```

## Project Rules

See `AGENTS.md` before changing solver code. Current development must follow the downloaded XPBD and Unified Particle Physics papers strictly, and new Taichi APIs must be checked against local or official documentation before use.
