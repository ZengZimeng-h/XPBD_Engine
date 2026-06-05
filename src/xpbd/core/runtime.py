"""Taichi runtime initialization helpers."""

import taichi as ti


def init_taichi_cuda(offline_cache: bool = False) -> None:
    """Initialize Taichi for the project's required CUDA backend."""
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=offline_cache)

