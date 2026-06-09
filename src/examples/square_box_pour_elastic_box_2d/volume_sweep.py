"""Parameter sweep for 2D square-box pouring fluid volume drift.

The scene is a single z-slice, so the reported "volume" is the same SPH
equivalent quantity used by the density constraint: sum(m / rho_i).
"""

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

import examples.square_box_pour_elastic_box_2d.run as example


@dataclass(frozen=True)
class SweepCase:
    case_id: str
    parameter: str
    value: float
    overrides: dict[str, float]


@dataclass(frozen=True)
class VolumeSample:
    case_id: str
    parameter: str
    value: float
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
    fluid_in_receiving_box_particles: int


@dataclass(frozen=True)
class VolumeSummary:
    case_id: str
    parameter: str
    value: float
    rest_volume: float
    initial_sph_ratio: float
    final_sph_ratio: float
    min_sph_ratio: float
    max_sph_ratio: float
    max_abs_sph_error: float
    initial_compression_ratio: float
    final_compression_ratio: float
    min_compression_ratio: float
    max_compression_ratio: float
    max_abs_compression_error: float
    final_avg_density_ratio: float
    final_max_density_ratio: float
    final_fluid_in_receiving_box_particles: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--sample-every", type=int, default=10)
    parser.add_argument("--dt", type=float, default=1.0 / 120.0)
    parser.add_argument("--substeps", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "square_box_pour_elastic_box_2d" / "volume_sweep",
    )
    parser.add_argument("--output-prefix", type=str, default="volume_sweep")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.steps < 0:
        raise ValueError("--steps must be non-negative")
    if args.sample_every < 1:
        raise ValueError("--sample-every must be at least 1")
    if args.dt <= 0.0:
        raise ValueError("--dt must be positive")
    if args.substeps < 1:
        raise ValueError("--substeps must be at least 1")
    if args.iterations < 1:
        raise ValueError("--iterations must be at least 1")


def make_sweep_cases() -> list[SweepCase]:
    base = example.parse_args([])
    values = {
        "fluid_radius": [0.0035, base.fluid_radius, 0.0065, 0.0080],
        "density_compliance": [0.0, 1.0e-7, base.density_compliance, 1.0e-5, 1.0e-4],
        "kernel_radius": [0.016, base.kernel_radius, 0.024, 0.030],
        "fluid_mass": [5.0e-4, base.fluid_mass, 2.0e-3, 4.0e-3],
    }

    cases = [
        SweepCase("baseline", "baseline", 0.0, {}),
    ]
    for parameter, parameter_values in values.items():
        base_value = float(getattr(base, parameter))
        for value in parameter_values:
            value = float(value)
            if abs(value - base_value) <= max(abs(base_value), 1.0) * 1.0e-12:
                continue
            case_id = f"{parameter}_{format_case_value(value)}"
            cases.append(SweepCase(case_id, parameter, value, {parameter: value}))
    return cases


def format_case_value(value: float) -> str:
    return f"{value:.3g}".replace("+", "").replace("-", "m").replace(".", "p")


def make_example_args(args: argparse.Namespace, case: SweepCase) -> argparse.Namespace:
    argv = [
        "--steps",
        str(args.steps),
        "--dt",
        str(args.dt),
        "--substeps",
        str(args.substeps),
        "--iterations",
        str(args.iterations),
    ]
    for name, value in case.overrides.items():
        argv.extend((f"--{name.replace('_', '-')}", str(value)))
    example_args = example.parse_args(argv)
    example.validate_args(example_args)
    return example_args


def collect_volume_sample(
    built: example.BuiltSquareBoxPourScene,
    example_args: argparse.Namespace,
    case: SweepCase,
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
    rest_volume = float(built.fluid_range.count) * particle_mass / rest_density
    density_floor = rest_density * 1.0e-6
    safe_density = np.maximum(fluid_density, density_floor)

    sph_volume = float(np.sum(particle_mass / safe_density))
    compression_volume = float(np.sum(particle_mass / np.maximum(safe_density, rest_density)))
    density_ratio = fluid_density / rest_density
    positive_violation = np.clip(density_ratio - 1.0, a_min=0.0, a_max=None)
    inside_receiving_box = fluid_in_receiving_box_mask(built, example_args, fluid_positions)

    return VolumeSample(
        case_id=case.case_id,
        parameter=case.parameter,
        value=case.value,
        step=step,
        time_seconds=step * float(example_args.dt),
        rest_volume=rest_volume,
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
        fluid_in_receiving_box_particles=int(inside_receiving_box.sum()),
    )


def fluid_in_receiving_box_mask(
    built: example.BuiltSquareBoxPourScene,
    args: argparse.Namespace,
    fluid_positions: np.ndarray,
) -> np.ndarray:
    inner_min_x = built.receiving_origin[0] + built.wall_thickness
    inner_max_x = built.receiving_origin[0] + built.receiving_size - built.wall_thickness
    inner_min_y = built.receiving_origin[1] + built.wall_thickness
    inner_max_y = built.receiving_origin[1] + built.receiving_size
    return (
        (fluid_positions[:, 0] >= inner_min_x - args.fluid_radius)
        & (fluid_positions[:, 0] <= inner_max_x + args.fluid_radius)
        & (fluid_positions[:, 1] >= inner_min_y - args.fluid_radius)
        & (fluid_positions[:, 1] <= inner_max_y + args.fluid_radius)
    )


def run_case(args: argparse.Namespace, case: SweepCase) -> tuple[list[VolumeSample], VolumeSummary]:
    example_args = make_example_args(args, case)
    built = example.build_scene(example_args)
    samples = [collect_volume_sample(built, example_args, case, 0)]
    for step in range(1, args.steps + 1):
        built.scene.step()
        if step % args.sample_every == 0 or step == args.steps:
            samples.append(collect_volume_sample(built, example_args, case, step))
    return samples, summarize_case(samples)


def summarize_case(samples: list[VolumeSample]) -> VolumeSummary:
    first = samples[0]
    last = samples[-1]
    sph = np.asarray([sample.sph_volume_ratio for sample in samples], dtype=np.float64)
    compression = np.asarray(
        [sample.compression_volume_ratio for sample in samples],
        dtype=np.float64,
    )
    return VolumeSummary(
        case_id=first.case_id,
        parameter=first.parameter,
        value=first.value,
        rest_volume=first.rest_volume,
        initial_sph_ratio=first.sph_volume_ratio,
        final_sph_ratio=last.sph_volume_ratio,
        min_sph_ratio=float(sph.min()),
        max_sph_ratio=float(sph.max()),
        max_abs_sph_error=float(np.max(np.abs(sph - 1.0))),
        initial_compression_ratio=first.compression_volume_ratio,
        final_compression_ratio=last.compression_volume_ratio,
        min_compression_ratio=float(compression.min()),
        max_compression_ratio=float(compression.max()),
        max_abs_compression_error=float(np.max(np.abs(compression - 1.0))),
        final_avg_density_ratio=last.avg_density_ratio,
        final_max_density_ratio=last.max_density_ratio,
        final_fluid_in_receiving_box_particles=last.fluid_in_receiving_box_particles,
    )


def write_dataclass_csv(rows: list[object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("cannot write empty CSV")
    fields = list(rows[0].__dataclass_fields__.keys())
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row.__dict__)


def write_plots(samples: list[VolumeSample], output_dir: Path, prefix: str) -> list[Path]:
    paths: list[Path] = []
    groups = sorted({sample.parameter for sample in samples if sample.parameter != "baseline"})
    for parameter in groups:
        group_samples = [sample for sample in samples if sample.parameter in ("baseline", parameter)]
        path = output_dir / f"{prefix}_{parameter}.png"
        write_parameter_plot(group_samples, parameter, path)
        paths.append(path)
    return paths


def write_parameter_plot(samples: list[VolumeSample], parameter: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cases = []
    seen = set()
    for sample in samples:
        if sample.case_id not in seen:
            cases.append((sample.case_id, sample.parameter, sample.value))
            seen.add(sample.case_id)

    fig, axes = plt.subplots(2, 1, figsize=(9.2, 7.0), sharex=True)
    for case_id, case_parameter, value in cases:
        case_samples = [sample for sample in samples if sample.case_id == case_id]
        label = "baseline" if case_parameter == "baseline" else f"{parameter}={value:g}"
        time_values = [sample.time_seconds for sample in case_samples]
        axes[0].plot(
            time_values,
            [sample.compression_volume_ratio for sample in case_samples],
            linewidth=2.0,
            label=label,
        )
        axes[1].plot(
            time_values,
            [sample.avg_density_ratio for sample in case_samples],
            linewidth=2.0,
            label=label,
        )

    axes[0].axhline(1.0, color="#444444", linestyle="--", linewidth=1.0)
    axes[0].set_ylabel("compression volume / rest")
    axes[0].set_title(f"2D Fluid Volume Drift: {parameter}")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best", fontsize=8)

    axes[1].axhline(1.0, color="#444444", linestyle="--", linewidth=1.0)
    axes[1].set_xlabel("time (s)")
    axes[1].set_ylabel("avg rho / rho0")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best", fontsize=8)

    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    validate_args(args)
    init_taichi_cuda()

    cases = make_sweep_cases()
    all_samples: list[VolumeSample] = []
    summaries: list[VolumeSummary] = []
    for index, case in enumerate(cases, start=1):
        print(f"case {index}/{len(cases)} {case.case_id}")
        samples, summary = run_case(args, case)
        all_samples.extend(samples)
        summaries.append(summary)
        print(
            "summary",
            case.case_id,
            f"final_compression={summary.final_compression_ratio:.6f}",
            f"max_abs_compression_error={summary.max_abs_compression_error:.6f}",
            f"final_sph={summary.final_sph_ratio:.6f}",
            f"final_avg_density={summary.final_avg_density_ratio:.6f}",
        )

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    samples_csv = args.output_dir / f"{args.output_prefix}_samples_{stamp}.csv"
    summary_csv = args.output_dir / f"{args.output_prefix}_summary_{stamp}.csv"
    write_dataclass_csv(all_samples, samples_csv)
    write_dataclass_csv(summaries, summary_csv)
    plot_paths = write_plots(all_samples, args.output_dir, f"{args.output_prefix}_{stamp}")

    print(f"samples_csv {samples_csv}")
    print(f"summary_csv {summary_csv}")
    for path in plot_paths:
        print(f"plot {path}")


if __name__ == "__main__":
    main()
