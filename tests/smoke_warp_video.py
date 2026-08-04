"""Record a short Warp simulation and validate the encoded MP4."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = PROJECT_ROOT / "src" / "examples" / "warp_fluid_box_3d" / "run.py"


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="warp_video_test_") as directory:
        output = Path(directory) / "test.mp4"
        subprocess.run(
            [
                sys.executable,
                str(EXAMPLE),
                "--steps",
                "8",
                "--steps-per-frame",
                "2",
                "--fps",
                "24",
                "--width",
                "640",
                "--height",
                "480",
                "--record",
                str(output),
            ],
            cwd=PROJECT_ROOT,
            check=True,
            text=True,
            capture_output=True,
        )
        probe = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,width,height,nb_frames",
                "-of",
                "default=noprint_wrappers=1",
                str(output),
            ],
            check=True,
            text=True,
            capture_output=True,
        ).stdout
        assert "codec_name=h264" in probe
        assert "width=640" in probe
        assert "height=480" in probe
        assert "nb_frames=5" in probe
        assert output.stat().st_size > 1024
    print("smoke_warp_video passed")


if __name__ == "__main__":
    main()
