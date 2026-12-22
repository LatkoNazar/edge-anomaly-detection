"""Exploratory operating point using the lower tail of proxy unknown distances."""

import csv

import numpy as np

from quality.incremental import LINK
from quality.online import (
    CATS,
    REPORT,
    descriptors,
    linked,
    records,
    route,
    save,
    stream,
)


def main():
    rows = records()
    y, _, s = np.array(rows).T
    x = descriptors(rows)
    fit = stream(s == "fit")
    scales = {}
    for h in ["none", *CATS]:
        banks = linked(x, fit[y[fit] != h]).active()
        cal = np.flatnonzero((s == "val") & (y != h))
        _, dist = route(x, banks, cal)
        scales[h] = float(np.quantile(dist[:, 1], 0.01))
    with (REPORT / "predictions.csv").open() as f:
        trials = list(csv.DictReader(f))
    out = []
    for h, limit in scales.items():
        sub = [r for r in trials if r["hidden"] == h]
        for r in sub:
            novelty = min(float(r["angular"]) * LINK / limit, float(r["patch"]))
            decision = (
                "new" if novelty > 1 else "defect" if float(r["local"]) > 1 else "good"
            )
            r["proxy_novelty"] = novelty
            r["proxy_decision"] = decision

        def n(t, d, sub=sub):
            return sum(r["truth"] == t and r["proxy_decision"] == d for r in sub)

        out.append(
            {
                "hidden": h,
                "limit": limit,
                "new_found": n("new", "new"),
                "new_as_defect": n("new", "defect"),
                "new_pass": n("new", "good"),
                "bad_new": n("defect", "new"),
                "bad_pass": n("defect", "good"),
                "good_reject": n("good", "defect"),
                "accuracy": np.mean([r["truth"] == r["proxy_decision"] for r in sub]),
            }
        )
    save("proxy", out, REPORT)
    save(
        "proxy_changes",
        [r for r in trials if r["proxy_decision"] != r["decision"]],
        REPORT,
    )


if __name__ == "__main__":
    main()
