"""CUDA-only NVIDIA Warp runtime initialization."""

from __future__ import annotations

import warp as wp


def init_warp_cuda(device_ordinal: int = 0) -> wp.context.Device:
    """Initialize Warp and return an explicit CUDA device.

    Selecting ``cuda:N`` and rejecting a missing/non-CUDA device is the Warp
    counterpart of the Taichi implementation's disabled CPU fallback.
    """

    wp.init()
    # Scene examples and render adapters historically read Taichi fields with
    # ``to_numpy()``. Keep that public readback spelling available while the
    # underlying object remains a native Warp array accepted by wp.launch().
    if not hasattr(wp.array, "to_numpy"):
        setattr(wp.array, "to_numpy", wp.array.numpy)
    if device_ordinal < 0 or device_ordinal >= wp.get_cuda_device_count():
        raise RuntimeError(
            f"CUDA device {device_ordinal} is unavailable; "
            f"Warp found {wp.get_cuda_device_count()} CUDA device(s)"
        )
    device = wp.get_device(f"cuda:{device_ordinal}")
    if not device.is_cuda:
        raise RuntimeError(f"Warp device {device} is not a CUDA device")
    wp.set_device(device)
    return device
