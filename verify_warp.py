"""Verify that NVIDIA Warp can compile and execute a kernel on CUDA."""

import warp as wp

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from warp_xpbd.core.runtime import init_warp_cuda


@wp.kernel
def square_indices(values: wp.array(dtype=wp.int32)):
    i = wp.tid()
    values[i] = i * i


def main() -> None:
    device = init_warp_cuda()
    values = wp.zeros(4, dtype=wp.int32, device=device)
    wp.launch(square_indices, dim=4, outputs=[values], device=device)
    wp.synchronize_device(device)
    print(f"warp_version {wp.__version__}")
    print(f"warp_device {device.alias}")
    print(f"kernel_result {values.numpy().tolist()}")


if __name__ == "__main__":
    main()
