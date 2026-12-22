import numpy as np
from PIL import Image, ImageOps

SIZE = 96


def tensor(im):
    rgb = (
        ImageOps.exif_transpose(im)
        .convert("RGB")
        .resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    )
    x = np.asarray(rgb, dtype=np.float32) / 255
    return np.ascontiguousarray(
        ((x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(2, 0, 1),
        dtype=np.float32,
    )


def read(path):
    with Image.open(path) as im:
        return tensor(im)


def split(root):
    paths = sorted((root / "train/good").glob("*.png"))
    if len(paths) < 20:
        raise ValueError("Need at least 20 normal training images")
    return [p for i, p in enumerate(paths) if i % 5], paths[::5]
