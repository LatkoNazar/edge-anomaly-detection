import csv

import numpy as np
import pytest

from quality.metrics import RESULT, calibrate, scores
from quality.report import aggregate


def test_no_test_images_in_calibration():
    rng = np.random.default_rng(42)
    x = rng.random((23, 32, 32), dtype=np.float32)
    weights, limit = calibrate(x, 20)
    x[20:] = 1000
    new, other = calibrate(x, 20)
    assert np.array_equal(weights, new)
    assert limit == other
    assert np.all(scores(x[20:] * weights) > limit)


def test_quality_summary_and_web_parity():
    with (RESULT / "overall.csv").open() as f:
        expected = {r["model"]: r for r in csv.DictReader(f)}
    actual = aggregate(write=False)
    assert len(actual) == 11
    for row in actual:
        for k, v in row.items():
            ref = expected[row["model"]][k]
            if k == "model" or v == "":
                assert ref == v
            else:
                assert float(ref) == pytest.approx(v)


def test_cpu_gpu_decisions():
    for cat in RESULT.iterdir():
        if not cat.is_dir():
            continue
        for name in ["patchcore", "student_teacher", "efficientad"]:

            def outcomes(path):
                with path.open() as f:
                    return {r["path"]: r["reject"] for r in csv.DictReader(f)}

            assert outcomes(cat / (name + "_fp32.csv")) == outcomes(
                cat / (name + "_gpu.csv")
            )
