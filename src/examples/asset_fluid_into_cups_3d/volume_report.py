"""Headless fluid-volume report for the mesh-asset cup example."""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from xpbd.core.runtime import init_taichi_cuda

import examples.asset_fluid_into_cups_3d.run as asset_example


@dataclass(frozen=True)
class VolumeSample:
    step: int
    time_seconds: float
    rest_volume: float
    sph_volume: float
    sph_volume_ratio: float
    compression_volume: float
    compression_volume_ratio: float
    avg_density_ratio: float
    min_density_ratio: float
    max_density_ratio: float
    avg_positive_density_violation: float
    fluid_min_y: float
    fluid_max_y: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--sample-every", type=int, default=5)
    parser.add_argument("--asset-spacing", type=float, default=0.025)
    parser.add_argument("--dt", type=float, default=1.0 / 120.0)
    parser.add_argument("--substeps", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--density-compliance", type=float, default=1.0e-4)
    parser.add_argument("--density-relaxation", type=float, default=0.2)
    parser.add_argument("--kernel-radius", type=float, default=0.036)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "asset_fluid_into_cups_3d")
    parser.add_argument("--output-prefix", type=str, default="fluid_volume")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.steps < 0:
        raise ValueError("--steps must be non-negative")
    if args.sample_every < 1:
        raise ValueError("--sample-every must be at least 1")
    for name in (
        "asset_spacing",
        "dt",
        "substeps",
        "iterations",
        "density_relaxation",
        "kernel_radius",
    ):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.density_compliance < 0:
        raise ValueError("--density-compliance must be non-negative")


def make_example_args(args: argparse.Namespace) -> argparse.Namespace:
    example_argv = [
        "--steps",
        str(args.steps),
        "--dt",
        str(args.dt),
        "--substeps",
        str(args.substeps),
        "--iterations",
        str(args.iterations),
        "--asset-spacing",
        str(args.asset_spacing),
        "--density-compliance",
        str(args.density_compliance),
        "--density-relaxation",
        str(args.density_relaxation),
        "--kernel-radius",
        str(args.kernel_radius),
    ]
    example_args = asset_example.parse_args(example_argv)
    asset_example.validate_args(example_args)
    return example_args


def collect_volume_sample(
    built: asset_example.BuiltAssetCupsScene,
    example_args: argparse.Namespace,
    step: int,
) -> VolumeSample:
    scene = built.scene
    if scene.state is None or scene.simulation is None or scene.simulation.density is None:
        raise RuntimeError("scene has no density state")

    scene.compute_densities()
    density = scene.simulation.density.density.to_numpy()
    positions = scene.state.x.to_numpy()
    fluid_slice = slice(built.fluid_range.start, built.fluid_range.stop)
    fluid_density = density[fluid_slice].astype(np.float64)
    fluid_positions = positions[fluid_slice].astype(np.float64)

    rest_density = float(built.rest_density)
    particle_mass = float(example_args.fluid_mass)
    rest_volume = built.fluid_range.count * particle_mass / rest_density
    density_floor = rest_density * 1.0e-6
    safe_density = np.maximum(fluid_density, density_floor)

    sph_volume = float(np.sum(particle_mass / safe_density))
    compression_volume = float(np.sum(particle_mass / np.maximum(safe_density, rest_density)))
    density_ratio = fluid_density / rest_density
    positive_violation = np.clip(density_ratio - 1.0, a_min=0.0, a_max=None)

    return VolumeSample(
        step=step,
        time_seconds=step * float(example_args.dt),
        rest_volume=float(rest_volume),
        sph_volume=sph_volume,
        sph_volume_ratio=sph_volume / rest_volume,
        compression_volume=compression_volume,
        compression_volume_ratio=compression_volume / rest_volume,
        avg_density_ratio=float(np.mean(density_ratio)),
        min_density_ratio=float(np.min(density_ratio)),
        max_density_ratio=float(np.max(density_ratio)),
        avg_positive_density_violation=float(np.mean(positive_violation)),
        fluid_min_y=float(np.min(fluid_positions[:, 1])),
        fluid_max_y=float(np.max(fluid_positions[:, 1])),
    )


def write_csv(samples: list[VolumeSample], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(VolumeSample.__dataclass_fields__.keys()))
        writer.writeheader()
        for sample in samples:
            writer.writerow(sample.__dict__)


def write_plot(samples: list[VolumeSample], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    time_values = np.asarray([sample.time_seconds for sample in samples], dtype=np.float64)
    sph_ratio = np.asarray([sample.sph_volume_ratio for sample in samples], dtype=np.float64)
    compression_ratio = np.asarray(
        [sample.compression_volume_ratio for sample in samples],
        dtype=np.float64,
    )
    avg_density_ratio = np.asarray([sample.avg_density_ratio for sample in samples], dtype=np.float64)
    max_density_ratio = np.asarray([sample.max_density_ratio for sample in samples], dtype=np.float64)

    fig, axes = plt.subplots(2, 1, figsize=(9.0, 6.5), sharex=True)
    axes[0].plot(time_values, sph_ratio, label="sum(m / rho_i)", color="#1f77b4", linewidth=2.0)
    axes[0].plot(
        time_values,
        compression_ratio,
        label="sum(m / max(rho_i, rho0))",
        color="#d62728",
        linewidth=2.0,
    )
    axes[0].axhline(1.0, color="#444444", linestyle="--", linewidth=1.0, label="rest volume")
    axes[0].set_ylabel("volume / rest volume")
    axes[0].set_title("Asset Cup Fluid Volume Estimate")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    axes[1].plot(time_values, avg_density_ratio, label="avg rho / rho0", color="#2ca02c", linewidth=2.0)
    axes[1].plot(time_values, max_density_ratio, label="max rho / rho0", color="#9467bd", linewidth=2.0)
    axes[1].axhline(1.0, color="#444444", linestyle="--", linewidth=1.0)
    axes[1].set_xlabel("time (s)")
    axes[1].set_ylabel("density ratio")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best")

    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    validate_args(args)
    init_taichi_cuda()

    example_args = make_example_args(args)
    built = asset_example.build_scene(example_args)
    samples: list[VolumeSample] = []
    samples.append(collect_volume_sample(built, example_args, 0))

    for step in range(1, args.steps + 1):
        built.scene.step()
        if step % args.sample_every == 0 or step == args.steps:
            samples.append(collect_volume_sample(built, example_args, step))
            latest = samples[-1]
            print(
                "sample",
                latest.step,
                f"time={latest.time_seconds:.4f}",
                f"compression_ratio={latest.compression_volume_ratio:.6f}",
                f"sph_ratio={latest.sph_volume_ratio:.6f}",
            )

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = args.output_dir / f"{args.output_prefix}_{stamp}.csv"
    png_path = args.output_dir / f"{args.output_prefix}_{stamp}.png"
    write_csv(samples, csv_path)
    write_plot(samples, png_path)

    first = samples[0]
    last = samples[-1]
    print(f"csv {csv_path}")
    print(f"plot {png_path}")
    print(f"rest_volume {first.rest_volume:.9e}")
    print(f"initial_compression_ratio {first.compression_volume_ratio:.6f}")
    print(f"final_compression_ratio {last.compression_volume_ratio:.6f}")
    print(f"initial_sph_ratio {first.sph_volume_ratio:.6f}")
    print(f"final_sph_ratio {last.sph_volume_ratio:.6f}")


if __name__ == "__main__":
    main()
