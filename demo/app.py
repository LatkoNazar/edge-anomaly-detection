import base64
import io
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from flask import Flask, abort, render_template, request, send_from_directory
from PIL import Image, ImageOps, UnidentifiedImageError

from demo.station import api
from shared.images import tensor
from shared.runtime import predict, session

app = Flask(__name__)
app.register_blueprint(api)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
ROOT = Path("artifacts/bottle")
NAMES = {
    "student_teacher": "Student–Teacher",
    "efficientad": "EfficientAD",
    "patchcore": "PatchCore",
}
SAMPLES = {
    "good": "Normal",
    "broken_large": "Large break",
    "broken_small": "Small break",
    "contamination": "Contamination",
}


@lru_cache(maxsize=9)
def load(name):
    return session(ROOT / (name + ".onnx")), json.loads(
        (ROOT / (name + ".json")).read_text()
    )["threshold"]


def png(im):
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def analyze(im, suffix):
    x = tensor(im)
    preview = ImageOps.exif_transpose(im).convert("RGB").resize((384, 384))
    rows = []
    for key, title in NAMES.items():
        model, threshold = load(key + suffix)
        values = predict(model, x)
        ratio = values / threshold
        alpha = Image.fromarray(np.uint8(np.clip(ratio, 0, 1) * 205)).resize(
            preview.size
        )
        overlay = Image.composite(
            Image.new("RGB", preview.size, "#ff5026"), preview, alpha
        )
        mask = Image.fromarray(np.uint8(ratio > 1) * 255).resize(
            preview.size, Image.Resampling.NEAREST
        )
        rows.append(
            {
                "title": title,
                "heat": png(overlay),
                "mask": png(mask),
                "score": float(values.max()),
                "threshold": threshold,
            }
        )
    return png(preview), rows


SITE = Path(os.getenv("STATION_SITE", "artifacts/site")).resolve()


@app.get("/<path:asset>")
def static_demo(asset):
    return send_from_directory(SITE, asset)


@app.route("/compare", methods=["GET", "POST"])
@app.route("/", methods=["GET", "POST"])
def index():
    if (
        request.path == "/"
        and request.method == "GET"
        and (SITE / "index.html").exists()
    ):
        return static_demo("index.html")
    samples = {k: Path("data/mvtec/bottle/test") / k / "000.png" for k in SAMPLES}
    available = {k: v for k, v in SAMPLES.items() if samples[k].is_file()}
    suffix = request.form.get("precision", "")
    if suffix not in ("", "_int8", "_fp16"):
        abort(400)
    image, rows = None, []
    if request.method == "POST":
        sample = request.form.get("sample")
        if sample and sample not in available:
            abort(400)
        source = samples[sample] if sample else request.files["image"].stream
        try:
            with Image.open(source, formats=["PNG", "JPEG", "WEBP"]) as im:
                if im.width * im.height > 16000000:
                    abort(413)
                image, rows = analyze(im, suffix)
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError):
            return "Use a valid PNG, JPEG or WebP image.", 400
    return render_template(
        "index.html", samples=available, rows=rows, image=image, suffix=suffix
    )


if __name__ == "__main__":
    app.run(
        host=os.getenv("STATION_HOST", "127.0.0.1"),
        port=int(os.getenv("STATION_PORT", "5050")),
    )
