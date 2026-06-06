"""Small transform math helpers shared by geometry and controllers."""

from __future__ import annotations

import numpy as np

Vec3 = tuple[float, float, float]


def rotation_matrix_xyz(rotation_euler: Vec3) -> np.ndarray:
    """Return a rotation matrix for radians in XYZ Euler order."""

    rx, ry, rz = (float(v) for v in rotation_euler)
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)

    rot_x = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.0, cx, -sx],
            [0.0, sx, cx],
        ],
        dtype=np.float32,
    )
    rot_y = np.asarray(
        [
            [cy, 0.0, sy],
            [0.0, 1.0, 0.0],
            [-sy, 0.0, cy],
        ],
        dtype=np.float32,
    )
    rot_z = np.asarray(
        [
            [cz, -sz, 0.0],
            [sz, cz, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    return rot_z @ rot_y @ rot_x
