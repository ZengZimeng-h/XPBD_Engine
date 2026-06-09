# Agent Notes

## Project Implementation Rules

Use Taichi as the main implementation language/runtime for simulation code in this project.

Use CUDA as the required backend for simulation development. The minimal verification script and main simulation entry points should initialize Taichi with CUDA and disable silent fallback to CPU:

```python
ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
```

CPU backend should not be used as the normal development target. Only use CPU if the user explicitly asks for a CPU fallback, comparison run, or debugging baseline.

## Conda Environment

Run this project from the dedicated conda environment instead of the base environment:

```text
taichi_xpbd
```

Current environment path:

```text
C:\Users\11597\miniconda3\envs\taichi_xpbd
```

Pinned runtime baseline:

```text
Python 3.11
taichi==1.7.4
numpy
pypdf
trimesh
scipy
rtree
networkx
vispy
pyglet
pysplashsurf
scikit-image
```

For interactive local work in PowerShell, activate the environment first. If the shell already has conda initialized, `conda activate taichi_xpbd` is enough; otherwise load the hook explicitly:

```powershell
& C:\Users\11597\miniconda3\shell\condabin\conda-hook.ps1
conda activate taichi_xpbd
```

For scripted runs from Codex or non-interactive PowerShell sessions, prefer `conda run` so the command is independent of shell activation state:

```powershell
C:\Users\11597\miniconda3\Scripts\conda.exe run -n taichi_xpbd python verify_taichi.py
C:\Users\11597\miniconda3\Scripts\conda.exe run -n taichi_xpbd python tests\smoke_xpbd_chain.py
```

Mesh asset loading and particle sampling depend on `trimesh` and its practical helper dependencies. If the environment is missing them, install them into the dedicated environment:

```powershell
C:\Users\11597\miniconda3\Scripts\conda.exe run -n taichi_xpbd python -m pip install trimesh scipy rtree networkx
```

Use these libraries for mesh parsing, scene concatenation, surface sampling support, and solid voxelization support. Do not hand-roll GLB/OBJ parsing while these dependencies are available.

Genesis-style transparent particle rendering depends on `vispy` and `pyglet`. These packages are rendering-only dependencies used to create an OpenGL window and apply RGBA alpha blending in the visual layer; they must not change simulation state or solver behavior. If the environment is missing them, install them into the dedicated environment:

```powershell
C:\Users\11597\miniconda3\Scripts\conda.exe run -n taichi_xpbd python -m pip install vispy pyglet
```

Fluid surface reconstruction rendering should follow Genesis' particle `vis_mode="recon"` path: reconstruct a visual mesh from particle positions through a `particles_to_mesh(positions, radius, backend)` style helper, defaulting to the Genesis `splashsurf` backend. This depends on `pysplashsurf`. `scikit-image` is only a fallback for the local `metaball` backend or when the native Genesis-style backend is unavailable. These are rendering-only dependencies used to build temporary visual meshes from fluid particles; they must not change XPBD state, density constraints, contact generation, or solver behavior. If the environment is missing them, install them into the dedicated environment:

```powershell
C:\Users\11597\miniconda3\Scripts\conda.exe run -n taichi_xpbd python -m pip install pysplashsurf scikit-image
```

Launch examples and windowed demos through this environment as well:

```powershell
C:\Users\11597\miniconda3\Scripts\conda.exe run -n taichi_xpbd python src\examples\fluid_into_elastic_rigid_cups_3d\run.py --show-window --duration 10 --keep-open --realtime
```

The environment must keep using Taichi CUDA with fallback disabled:

```python
ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
```

If `conda run` prints `Did not find path entry C:\Users\11597\miniconda3\bin`, treat it as a conda path warning, not as a failed simulation run. Check the process exit code and the Taichi CUDA initialization result.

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

For fluid, contact, fluid-solid coupling, neighbor-based particle interaction, and the overall particle simulation loop, follow the Unified Particle Physics paper first. Use the XPBD paper to add compliant constraint updates, accumulated Lagrange multipliers, and time-step-independent stiffness to those constraints. Do not replace UPP fluid behavior with ad hoc density pulling, free-surface density correction, artificial pressure, or scene-specific stabilization unless the paper basis and the controlled approximation are documented first.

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

Genesis can be used as an architectural reference for the high-level `Scene/add_entity/build/step` workflow, but this project is XPBD-only. Do not introduce Genesis-style multi-solver, coupler, or broad material/morph hierarchies unless the user explicitly changes the scope. Prefer the lightweight `Scene + XPBDSimulation + Specs + ParticleRange` structure for core scene assembly.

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

## Reading PDF Papers

When a task asks to read or summarize a local paper PDF, read from the local file first instead of relying on memory. Start by checking that the PDF exists and identifying available extraction tools:

```powershell
Get-Item papers\Macklin_2014_Unified_Particle_Physics_for_Real-Time_Applications.pdf
Get-Command pdftotext -ErrorAction SilentlyContinue
```

If `pdftotext` is unavailable, use Python PDF libraries already available in the environment. `pypdf` is currently available in this workspace. On Windows, force UTF-8 output before printing extracted text, because PowerShell may otherwise fail on ligatures and other PDF text characters:

```powershell
@'
from pypdf import PdfReader
import sys
sys.stdout.reconfigure(encoding="utf-8")

path = r"papers\Macklin_2014_Unified_Particle_Physics_for_Real-Time_Applications.pdf"
reader = PdfReader(path)
print("pages", len(reader.pages))
for i, page in enumerate(reader.pages):
    text = page.extract_text() or ""
    text = " ".join(text.split())
    print(f"\n--- PAGE {i + 1} ---")
    print(text[:3000])
'@ | python -
```

Read papers structurally, not by isolated keyword hits. First extract the page count, title, abstract, introduction, contribution list, section headings, method sections, results, and limitations. Then revisit the sections relevant to the implementation question and tie any summary or design decision back to the paper's equations, algorithm boxes, or stated approximations.

For the core XPBD references, prefer this order when reading for implementation work:

```text
1. Abstract, introduction, and contribution list.
2. Simulation loop or algorithm overview.
3. Constraint definitions and equations relevant to the requested feature.
4. Implementation details, CUDA/parallelism notes, and approximations.
5. Results, limitations, and future work.
```

If text extraction is incomplete or garbled, do not guess. Try another local extractor from the bundled workspace dependencies, inspect page images if necessary, or consult official/source copies only as a fallback. Document any uncertainty before using the paper to justify solver logic.

## Searching Files On Windows

Prefer `rg` for text and file searches when it is available, because it is much faster than recursive PowerShell searches.

In this workspace, `rg` may not be installed in the active PowerShell environment. If `rg` is unavailable, do not treat that as a blocker. Fall back to native PowerShell commands:

```powershell
Get-ChildItem -Recurse -File | Select-String -Pattern "search text"
```

For scoped searches, constrain the directory first to reduce noise and runtime:

```powershell
Get-ChildItem docs\taichi_api -Recurse -File | Select-String -Pattern "Window.show"
```

When reading Markdown or other project documents during these searches, keep using explicit UTF-8 where applicable.
