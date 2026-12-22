import csv
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from sklearn.metrics import f1_score, roc_auc_score

from demo.app import app
from evaluate import aupro
from shared.images import split, tensor


def test_split():
    paths, valid = split(Path("data/mvtec/bottle"))
    assert len(paths) == 167 and len(valid) == 42 and not set(paths) & set(valid)


test_split = pytest.mark.skipif(
    not Path("data/mvtec/bottle").exists(), reason="requires bottle"
)(test_split)


def test_input():
    x = tensor(Image.new("L", (10, 8)))
    assert x.shape == (3, 96, 96) and x.dtype == np.float32


def test_regions():
    mask = np.array([[[1, 0, 0], [0, 0, 0], [0, 1, 1]]], bool)
    assert aupro(mask, mask.astype(float)) == pytest.approx(1)
    assert aupro(mask, 1.0 - mask) == pytest.approx(0)
    scores = np.array([[[1, 0.5, 0.5], [0.5, 0.5, 0.5], [0.5, 0, 0]]])
    assert aupro(mask, scores) == pytest.approx(0.5)


def test_benchmark():
    root = Path("benchmarks/bottle")
    rows = list(csv.DictReader((root / "summary.csv").open()))
    assert len(rows) == 9
    for row in rows:
        data = list(csv.DictReader((root / (row["model"] + ".csv")).open()))
        assert len({d["path"] for d in data}) == 83
        y = [int(d["defect"]) for d in data]
        scores = np.array([float(d["score"]) for d in data])
        assert sum(y) == 63
        assert roc_auc_score(y, scores) == pytest.approx(
            float(row["image_auc"]), abs=1e-6
        )
        assert f1_score(y, scores > float(row["threshold"])) == pytest.approx(
            float(row["f1"]), abs=1e-6
        )


def test_form():
    client = app.test_client()
    assert client.get("/").status_code == 200
    assert client.post("/", data={"sample": "../foo"}).status_code == 400
    assert client.post("/", data={"precision": "../foo"}).status_code == 400


@pytest.mark.skipif(
    not Path("artifacts/bottle/patchcore.onnx").exists(), reason="requires models"
)
@pytest.mark.parametrize("suffix", ["", "_fp16", "_int8"])
def test_demo(suffix):
    client = app.test_client()
    for sample in ["good", "broken_large", "broken_small", "contamination"]:
        response = client.post("/", data={"precision": suffix, "sample": sample})
        assert (
            response.status_code == 200 and response.data.count(b"data:image/png") == 7
        )
