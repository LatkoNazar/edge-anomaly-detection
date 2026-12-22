"""Count exact corrections, regressions and errors whose type changed."""

import csv
from collections import Counter
from pathlib import Path

REPORT = Path("benchmarks/online")


def summarize(rows):
    counts = Counter(r["change"] for r in rows)

    def error(truth, decision, key="decision"):
        return sum(r["truth"] == truth and r[key] == decision for r in rows)

    return {
        "n": len(rows),
        "previous_errors": counts["fixed"] + counts["unresolved"],
        "fixed": counts["fixed"],
        "unresolved": counts["unresolved"],
        "regressed": counts["regressed"],
        "current_errors": counts["unresolved"] + counts["regressed"],
        "previous_missed": error("defect", "good", "previous"),
        "missed": error("defect", "good"),
        "previous_false_novel": error("defect", "new", "previous"),
        "false_novel": error("defect", "new"),
        "previous_false_alarm": error("good", "defect", "previous"),
        "false_alarm": error("good", "defect"),
        "good_as_new": error("good", "new"),
    }


def main():
    with (REPORT / "predictions.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["hidden"] == "none"]
    result = [{"category": "all", **summarize(rows)}]
    for category in sorted({r["category"] for r in rows}):
        result.append(
            {
                "category": category,
                **summarize([r for r in rows if r["category"] == category]),
            }
        )
    for name, data in [
        ("paired", result),
        ("errors", [r for r in rows if r["change"] != "kept"]),
    ]:
        with (REPORT / (name + ".csv")).open("w") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(data)


if __name__ == "__main__":
    main()
