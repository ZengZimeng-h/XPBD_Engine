"""Run and optionally record a Warp CUDA XPBD fluid box."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from warp_xpbd.scene.fluid_box import FluidBoxConfig, WarpFluidBoxSimulation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--steps-per-frame", type=int, default=4)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument(
        "--fluid-shape",
        type=int,
        nargs=3,
        metavar=("NX", "NY", "NZ"),
        default=FluidBoxConfig().shape,
        help="fluid particle lattice dimensions",
    )
    parser.add_argument(
        "--density-damping-beta",
        "--fluid-viscosity",
        dest="density_damping_beta",
        type=float,
        default=0.0,
        help="XPBD density-constraint damping; 5000 matches the high-viscosity fluid examples",
    )
    parser.add_argument("--record", type=Path)
    return parser.parse_args()


def project(points: np.ndarray, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    yaw = np.deg2rad(-28.0)
    pitch = np.deg2rad(14.0)
    ry = np.array(
        [[np.cos(yaw), 0.0, np.sin(yaw)], [0.0, 1.0, 0.0], [-np.sin(yaw), 0.0, np.cos(yaw)]],
        dtype=np.float32,
    )
    rx = np.array(
        [[1.0, 0.0, 0.0], [0.0, np.cos(pitch), -np.sin(pitch)], [0.0, np.sin(pitch), np.cos(pitch)]],
        dtype=np.float32,
    )
    camera = points @ (ry @ rx).T
    scale = min(width / 1.65, height / 1.65)
    screen = np.empty((len(points), 2), dtype=np.float32)
    screen[:, 0] = width * 0.5 + camera[:, 0] * scale
    screen[:, 1] = height * 0.89 - camera[:, 1] * scale
    return screen, camera[:, 2]


def render_frame(
    positions: np.ndarray,
    config: FluidBoxConfig,
    width: int,
    height: int,
    frame_index: int,
) -> Image.Image:
    image = Image.new("RGB", (width, height), (9, 14, 27))
    draw = ImageDraw.Draw(image, "RGBA")

    lo = np.asarray(config.box_min, dtype=np.float32)
    hi = np.asarray(config.box_max, dtype=np.float32)
    corners = np.array(
        [[x, y, z] for z in (lo[2], hi[2]) for y in (lo[1], hi[1]) for x in (lo[0], hi[0])],
        dtype=np.float32,
    )
    corner_screen, _ = project(corners, width, height)
    edges = (
        (0, 1), (0, 2), (1, 3), (2, 3),
        (4, 5), (4, 6), (5, 7), (6, 7),
        (0, 4), (1, 5), (2, 6), (3, 7),
    )
    for a, b in edges:
        draw.line(
            [tuple(corner_screen[a]), tuple(corner_screen[b])],
            fill=(115, 169, 214, 100),
            width=2,
        )

    screen, depth = project(positions, width, height)
    order = np.argsort(depth)
    radius = max(3, int(config.particle_radius * min(width, height) / 1.65))
    for i in order:
        px, py = screen[i]
        normalized_y = np.clip(positions[i, 1] / config.box_max[1], 0.0, 1.0)
        color = (
            int(35 + 35 * normalized_y),
            int(125 + 75 * normalized_y),
            int(225 + 25 * normalized_y),
            210,
        )
        draw.ellipse(
            (px - radius, py - radius, px + radius, py + radius),
            fill=color,
            outline=(175, 225, 255, 175),
            width=1,
        )
    draw.text((24, 20), "NVIDIA Warp · CUDA XPBD fluid", fill=(225, 238, 255, 235))
    draw.text((24, 44), f"frame {frame_index:04d}  particles {len(positions)}", fill=(150, 185, 220, 220))
    return image


def encode_video(frame_dir: Path, output: Path, fps: int) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required to encode the recording")
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-framerate",
            str(fps),
            "-i",
            str(frame_dir / "frame_%05d.png"),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            str(output),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )


def main() -> None:
    args = parse_args()
    if args.steps < 0 or args.steps_per_frame < 1 or args.fps < 1:
        raise ValueError("steps must be non-negative; steps-per-frame and fps must be positive")
    if any(size < 1 for size in args.fluid_shape):
        raise ValueError("--fluid-shape dimensions must be positive")
    if args.density_damping_beta < 0.0:
        raise ValueError("--density-damping-beta/--fluid-viscosity must be non-negative")
    config = replace(
        FluidBoxConfig(),
        shape=tuple(args.fluid_shape),
        density_damping_beta=args.density_damping_beta,
    )
    simulation = WarpFluidBoxSimulation(config)
    frame_dir: Path | None = None
    if args.record:
        frame_dir = Path(tempfile.mkdtemp(prefix="warp_xpbd_frames_"))

    frame_index = 0
    try:
        if frame_dir:
            render_frame(
                simulation.positions_numpy(),
                simulation.config,
                args.width,
                args.height,
                frame_index,
            ).save(frame_dir / f"frame_{frame_index:05d}.png")
            frame_index += 1
        for step in range(args.steps):
            simulation.step()
            if frame_dir and (step + 1) % args.steps_per_frame == 0:
                render_frame(
                    simulation.positions_numpy(),
                    simulation.config,
                    args.width,
                    args.height,
                    frame_index,
                ).save(frame_dir / f"frame_{frame_index:05d}.png")
                frame_index += 1
        if frame_dir and args.record:
            encode_video(frame_dir, args.record.resolve(), args.fps)
    finally:
        if frame_dir is not None:
            shutil.rmtree(frame_dir)

    positions = simulation.positions_numpy()
    stats = simulation.density_stats()
    lower = np.asarray(simulation.config.box_min) + simulation.config.particle_radius
    upper = np.asarray(simulation.config.box_max) - simulation.config.particle_radius
    boundary_violation = np.maximum(
        np.maximum(lower - positions, positions - upper),
        0.0,
    )
    print("example warp_fluid_box_3d")
    print(f"backend {simulation.device.alias}")
    print(f"particles {simulation.fluid_count}")
    print(f"boundary_particles {simulation.boundary_count}")
    print(f"steps {args.steps}")
    print(f"rest_density {simulation.rest_density:.6f}")
    print(f"density_damping_beta {simulation.config.density_damping_beta:.6e}")
    print(f"fluid_viscosity_alias {simulation.config.density_damping_beta:.6e}")
    print(f"min_y {positions[:, 1].min():.6f}")
    print(f"max_y {positions[:, 1].max():.6f}")
    print(f"max_boundary_violation {boundary_violation.max():.6e}")
    print(f"max_contacts_seen {simulation.max_contacts_seen}")
    print(f"contact_overflows {simulation.max_contact_overflows}")
    for key, value in stats.items():
        print(f"{key} {value:.6e}")
    if args.record:
        print(f"video {args.record.resolve()}")


if __name__ == "__main__":
    main()
