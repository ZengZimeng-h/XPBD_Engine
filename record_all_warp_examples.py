"""Run every legacy project example on Warp CUDA and record an MP4."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
import shutil
import subprocess
import sys
import time


PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = (PROJECT_ROOT / "outputs" / "warp_all_examples").resolve()
RUN_WARP = PROJECT_ROOT / "run_warp.py"


@dataclass(frozen=True)
class ExampleRecording:
    name: str
    steps: int | None
    record_every: int = 2
    extra_args: tuple[str, ...] = field(default_factory=tuple)
    static_video: bool = False

    @property
    def script(self) -> Path:
        return PROJECT_ROOT / "src" / "examples" / self.name / "run.py"


EXAMPLES = (
    ExampleRecording("asset_deformable_drop_3d", 180, extra_args=("--render-backend", "ggui")),
    ExampleRecording("asset_fluid_into_cups_3d", 240, extra_args=("--render-backend", "ggui")),
    ExampleRecording("asset_tetrahedral_shell_cup_drop_3d", 180),
    ExampleRecording("asset_tetrahedral_shell_cup_water_3d", 120, record_every=1),
    ExampleRecording(
        "asset_tetrahedral_shell_pouring_cups_3d",
        240,
        extra_args=("--render-backend", "ggui"),
    ),
    ExampleRecording("asset_triangular_shell_cup_water_3d", 240),
    ExampleRecording("cantilever_beam_2d", 180),
    ExampleRecording(
        "fluid_into_elastic_rigid_cups_3d",
        180,
        extra_args=("--render-backend", "ggui"),
    ),
    ExampleRecording("particle_viewer_3d", 240),
    ExampleRecording("peeled_shell_hard_cup_water_3d", 180),
    ExampleRecording("pouring_cups_3d", 360, record_every=3),
    ExampleRecording("spatial_hash_3d", None, static_video=True),
    ExampleRecording("square_box_pour_elastic_box_2d", 240),
    ExampleRecording(
        "tetrahedral_cantilever_beam_3d",
        180,
        extra_args=("--quality", "preview"),
    ),
    ExampleRecording("tetrahedral_fem_cup_water_3d", 180),
    ExampleRecording("triangular_fem_cup_water_2d", 180),
    ExampleRecording("xpbd_chain_3d", 240),
)


def encode_video(frame_dir: Path, output: Path, static: bool) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required")
    command = [ffmpeg, "-y"]
    if static:
        command += [
            "-loop",
            "1",
            "-framerate",
            "30",
            "-i",
            str(frame_dir / "frame_00000.png"),
            "-t",
            "4",
        ]
    else:
        command += [
            "-framerate",
            "30",
            "-i",
            str(frame_dir / "frame_%05d.png"),
        ]
    command += [
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        str(output),
    ]
    subprocess.run(command, check=True, capture_output=True, text=True)


def inspect_video(path: Path) -> dict[str, object]:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,width,height,avg_frame_rate,nb_frames",
        "-show_entries",
        "format=duration,size",
        "-of",
        "json",
        str(path),
    ]
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    payload = json.loads(completed.stdout)
    stream = payload["streams"][0]
    video_format = payload["format"]
    return {
        "codec": stream["codec_name"],
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "frame_rate": stream["avg_frame_rate"],
        "frames": int(stream.get("nb_frames", 0)),
        "duration": float(video_format["duration"]),
        "bytes": int(video_format["size"]),
    }


def safe_remove_frames(frame_dir: Path) -> None:
    resolved = frame_dir.resolve()
    if resolved.parent != OUTPUT_ROOT or not resolved.name.endswith("_frames"):
        raise RuntimeError(f"refusing to remove unexpected frame directory: {resolved}")
    shutil.rmtree(resolved)


def record(example: ExampleRecording) -> dict[str, object]:
    frame_dir = OUTPUT_ROOT / f"{example.name}_frames"
    video = OUTPUT_ROOT / f"{example.name}.mp4"
    preview = OUTPUT_ROOT / f"{example.name}_preview.png"
    log = OUTPUT_ROOT / f"{example.name}.log"
    if frame_dir.exists():
        safe_remove_frames(frame_dir)
    frame_dir.mkdir(parents=True)

    environment = os.environ.copy()
    environment.update(
        {
            "XPBD_BACKEND": "warp",
            "XPBD_RECORD_FRAMES": str(frame_dir),
            "XPBD_RECORD_EVERY": str(example.record_every),
            "XPBD_RECORD_OFFSCREEN": "1",
        }
    )
    command = [
        sys.executable,
        str(RUN_WARP),
        str(example.script),
        "--show-window",
    ]
    if example.steps is not None:
        command += ["--steps", str(example.steps)]
    command += list(example.extra_args)

    started = time.perf_counter()
    completed = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        env=environment,
        capture_output=True,
        text=True,
    )
    elapsed = time.perf_counter() - started
    log.write_text(
        completed.stdout + "\n--- STDERR ---\n" + completed.stderr,
        encoding="utf-8",
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"{example.name} exited with {completed.returncode}; see {log}"
        )

    frames = sorted(frame_dir.glob("frame_*.png"))
    minimum_frames = 1 if example.static_video else 2
    if len(frames) < minimum_frames:
        raise RuntimeError(
            f"{example.name} produced {len(frames)} frame(s), expected at least {minimum_frames}"
        )
    encode_video(frame_dir, video, example.static_video)
    metadata = inspect_video(video)
    if metadata["codec"] != "h264" or metadata["frames"] < minimum_frames:
        raise RuntimeError(f"{example.name} video validation failed: {metadata}")
    shutil.copy2(frames[len(frames) // 2], preview)
    safe_remove_frames(frame_dir)
    return {
        "name": example.name,
        "status": "passed",
        "steps": example.steps,
        "captured_frames": len(frames),
        "simulation_wall_seconds": elapsed,
        "video": str(video),
        "preview": str(preview),
        "log": str(log),
        **metadata,
    }


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    for index, example in enumerate(EXAMPLES, start=1):
        print(f"[{index:02d}/{len(EXAMPLES):02d}] recording {example.name}", flush=True)
        try:
            result = record(example)
        except Exception as error:
            failure = {
                "name": example.name,
                "status": "failed",
                "error": str(error),
            }
            failures.append(failure)
            results.append(failure)
            print(f"  FAILED: {error}", flush=True)
        else:
            results.append(result)
            print(
                f"  passed: {result['captured_frames']} frames, "
                f"{result['duration']:.2f}s video",
                flush=True,
            )

    manifest = OUTPUT_ROOT / "manifest.json"
    manifest.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"manifest {manifest}", flush=True)
    print(f"passed {len(results) - len(failures)}", flush=True)
    print(f"failed {len(failures)}", flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
