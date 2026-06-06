"""Smoke test mesh asset dependencies in the conda environment."""

import networkx
import rtree
import scipy
import trimesh


def main() -> None:
    print(f"trimesh {trimesh.__version__}")
    print(f"scipy {scipy.__version__}")
    print(f"rtree {rtree.__version__}")
    print(f"networkx {networkx.__version__}")


if __name__ == "__main__":
    main()
