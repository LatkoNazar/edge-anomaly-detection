"""Make a 30 Hz virtual camera alternating good and defective bottle samples."""

import argparse
import json
import subprocess
from pathlib import Path

from PIL import Image

from quality.cache import ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    samples = json.loads(Path("artifacts/site/manifest.json").read_text())["bottle"][
        "samples"
    ]
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "640x480",
        "-framerate",
        "30",
        "-i",
        "-",
        "-pix_fmt",
        "yuv420p",
        str(args.output),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
        for row in samples:
            with Image.open(ROOT / "bottle" / "test" / row["name"] / row["file"]) as im:
                frame = Image.new("RGB", (640, 480), "white")
                frame.paste(
                    im.convert("RGB").resize((480, 480), Image.Resampling.BILINEAR),
                    (80, 0),
                )
                process.stdin.write(frame.tobytes() * 15)
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, cmd)


if __name__ == "__main__":
    main()
