"""Taichi runtime initialization helpers."""

import os

import taichi as ti


def init_taichi_cuda(offline_cache: bool = False) -> None:
    """Initialize Taichi for the project's required CUDA backend."""
    if os.environ.get("XPBD_BACKEND", "").lower() == "warp":
        # Compatibility entry point used by existing examples. Simulation
        # remains Warp-native; render-only code may initialize Taichi
        # separately if an interactive Taichi GGUI window is requested.
        from warp_xpbd.core.runtime import init_warp_cuda

        init_warp_cuda()
        # Existing GGUI renderers remain a visual-only Taichi layer. They
        # receive synchronized copies of Warp positions and never participate
        # in simulation or constraint solving.
        ti.init(
            arch=ti.cuda,
            enable_fallback=False,
            offline_cache=offline_cache,
        )
        return
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=offline_cache)
