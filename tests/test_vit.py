import numpy as np

from quality.vit_eval import BASE, DEST, NEW, crossfit, params, predict
from quality.vit_report import index, read


def test_vit_metrics_and_pairing():
    scores = read(DEST / "decisions.csv")
    results = read(DEST / "results.csv")
    base = index(read(DEST.parent / "edge/relative.csv"))
    assert {r["profile"] for r in results} == set(BASE) | set(NEW)
    for model in results:
        subset = index([r for r in scores if r["profile"] == model["profile"]])
        assert base.keys() == subset.keys()
        for k, r in subset.items():
            assert base[k]["defect"] == r["defect"]
            assert int(r["reject"]) == (float(r["score"]) > float(r["threshold"]))
        assert sum(r["reject"] == r["defect"] for r in subset.values()) == int(
            model["correct"]
        )
    for r in read(DEST / "paired.csv"):
        assert int(r["correct"]) - int(r["base_correct"]) == int(r["fixed"]) - int(
            r["regressed"]
        )


def test_crossfit_heldout_normal():
    m = np.random.default_rng(42).random((10, 8, 8)).astype("f")
    for texture in [True, False]:
        r, _ = crossfit(m, "q_detail", texture)
        held = predict(m[:1], *params(m[1:], "q_detail", texture))
        np.testing.assert_allclose(r[:1], held)


def test_vit_replay():
    replay = read(DEST / "replay.csv")
    profile = replay[0]["profile"]
    reference = index(
        [r for r in read(DEST / "decisions.csv") if r["profile"] == profile]
    )
    actual = index(replay)
    assert actual.keys() == reference.keys()
    for key, x in actual.items():
        assert x["profile"] == profile and reference[key]["reject"] == x["reject"]
        assert float(x["file_ms"]) > float(x["model_ms"]) > 0
