# Agent Notes

## Project Implementation Rules

Use Taichi as the main implementation language/runtime for simulation code in this project.

Use CUDA as the required backend for simulation development. The minimal verification script and main simulation entry points should initialize Taichi with CUDA and disable silent fallback to CPU:

```python
ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
```

CPU backend should not be used as the normal development target. Only use CPU if the user explicitly asks for a CPU fallback, comparison run, or debugging baseline.

Before using any new Taichi API, verify that it is supported by the available Taichi documentation. Prefer the local offline docs when possible:

```powershell
Get-Content docs\taichi_api\README.txt -Encoding UTF8
```

The local API reference is under:

```text
docs/taichi_api/
```

If local docs are insufficient, consult the official Taichi documentation before introducing the API. Do not assume an API exists based only on memory.

The core algorithmic references for the XPBD solver and unified particle simulation design are the downloaded papers:

```text
papers/Macklin_2014_Unified_Particle_Physics_for_Real-Time_Applications.pdf
papers/Macklin_Muller_Chentanez_2016_XPBD_Position-Based_Simulation_of_Compliant_Constrained_Dynamics.pdf
```

Use these papers as the primary references when designing constraints, compliance handling, particle-based fluids, elastic bodies, contact, and fluid-solid coupling. Do not continue with an MPM-based solver design for this project unless the user explicitly requests a separate comparison or baseline.

During the current development stage, implementations must follow the algorithms in these papers strictly. Before adding or changing solver logic, check the relevant paper section first and keep the code aligned with the paper's equations and simulation loop.

For XPBD constraints, preserve the paper's compliant constraint update structure:

```text
alpha_tilde = compliance / dt^2
delta_lambda = (-C(x) - alpha_tilde * lambda) /
               (sum_i w_i |grad_i C|^2 + alpha_tilde)
delta_x_i = w_i * grad_i C * delta_lambda
lambda += delta_lambda
```

Any engineering adaptation for CUDA parallelism, memory layout, graph coloring, fixed-capacity buffers, or batching must be documented in code comments or nearby docs. The note must explain why the adaptation is equivalent to, or a controlled approximation of, the paper algorithm. Do not introduce undocumented solver heuristics.

Example scenes and validation cases must not drive changes to core APIs merely for scene setup. Put example-only particle layouts, analytic test initialization, procedural demo topology, and validation helpers under `src/examples/` or `tests/`. Promote code into `src/xpbd/` only when it is a reusable simulation primitive needed by the engine itself.

## Reading Project Documents

Project Markdown documents are written in UTF-8. On Windows PowerShell, the default console encoding may display Chinese text as mojibake even when the file is valid.

Use explicit UTF-8 when reading Markdown files:

```powershell
Get-Content docs\3d_xpbd_simulation_plan.md -Encoding UTF8
```

For a quick preview:

```powershell
Get-Content docs\3d_xpbd_simulation_plan.md -Encoding UTF8 -TotalCount 40
```

Do not treat garbled Chinese output from plain `Get-Content` as evidence that the document is corrupted. Re-read with `-Encoding UTF8` before making edits or conclusions.
