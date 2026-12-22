"""Download one MVTec AD category from the pinned Voxel51 mirror."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

base = "https://huggingface.co/datasets/Voxel51/mvtec-ad/resolve/30a183a3b96e3aef953f230784b123b719b09d97/"


def download(pair):
    src, dst = pair
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    tmp = dst.with_suffix(".part")
    subprocess.run(
        [
            "curl",
            "-fsSL",
            "--retry",
            "7",
            "--max-time",
            "100",
            base + src,
            "-o",
            str(tmp),
        ],
        check=True,
    )
    tmp.replace(dst)


def main(category):
    root = Path("data/mvtec") / category
    files = {}
    for s in json.loads(
        subprocess.check_output(
            ["curl", "-fsSL", "--retry", "7", base + "samples.json"]
        )
    )["samples"]:
        if s["category"]["label"] != category:
            continue
        defect = s["defect"]["label"]
        name = Path(s["filepath"]).stem.split("-")[0]
        files[root / s["split"] / defect / (name + ".png")] = s["filepath"]
        if defect != "good":
            files[root / "ground_truth" / defect / (name + "_mask.png")] = s[
                "defect_mask"
            ]["mask_path"]
    if not files or (category == "bottle" and len(files) != 355):
        raise ValueError(len(files))
    with ThreadPoolExecutor(10) as pool:
        list(pool.map(download, [(src, dst) for dst, src in files.items()]))
    print(category, len(files))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "bottle")
