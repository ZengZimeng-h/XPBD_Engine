"""Public symbol and Scene method-signature parity checks."""

from __future__ import annotations

import inspect
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import xpbd.collision as ti_collision
import xpbd.constraints as ti_constraints
import xpbd.scene as ti_scene
import warp_xpbd.collision as wp_collision
import warp_xpbd.constraints as wp_constraints
import warp_xpbd.scene as wp_scene


def main() -> None:
    assert set(ti_collision.__all__) == set(wp_collision.__all__)
    assert set(ti_constraints.__all__) == set(wp_constraints.__all__)
    assert set(ti_scene.__all__) == set(wp_scene.__all__) - {
        "FluidBoxConfig",
        "WarpFluidBoxSimulation",
    }

    public_scene_methods = [
        name
        for name, value in inspect.getmembers(ti_scene.Scene, inspect.isfunction)
        if not name.startswith("_")
    ]
    for name in public_scene_methods:
        ti_signature = inspect.signature(getattr(ti_scene.Scene, name))
        wp_signature = inspect.signature(getattr(wp_scene.Scene, name))
        assert ti_signature == wp_signature, (
            f"Scene.{name}: {ti_signature} != {wp_signature}"
        )
    print("smoke_warp_api_parity passed")
    print(f"scene_methods {len(public_scene_methods)}")


if __name__ == "__main__":
    main()
