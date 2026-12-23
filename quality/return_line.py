"""Replay a scheduled product change using two frozen DINOv2 snapshots."""

import csv
import json
import random
from collections import Counter, deque
from pathlib import Path

ROOT = Path("benchmarks")
OUT = ROOT / "return_line"
WARMUP = 100
HZ = 10
TIMEOUT = 8 * HZ
DELAYS = (0, 2, 6, 12, None)
CAPACITIES = (8, 16, 32, 64)
SEEDS = (42, 43, 44)
MODES = ("mixed", "burst")


def load():
    runs = {}
    with (ROOT / "online" / "predictions.csv").open() as f:
        for r in csv.DictReader(f):
            key = r["category"] + "/" + r["path"]
            runs.setdefault(r["hidden"], {})[key] = r["decision"]
    return runs


def sequence(keys, product, seed, mode):
    rng = random.Random(seed)
    fresh, old = [], []
    for key in sorted(keys):
        (fresh if key.split("/")[0] == product else old).append(key)
    rng.shuffle(old)
    rng.shuffle(fresh)
    first = next(k for k in fresh if "/test/good/" not in k)
    fresh.remove(first)
    prefix = old[:WARMUP] + [first]
    if mode == "burst":
        prefix.extend(fresh[:31])
        fresh = fresh[31:]
    rest = old[WARMUP:] + fresh
    rng.shuffle(rest)
    return prefix + rest


def replay(order, before, after, delay, capacity):
    """One intake slot per 200 ms and one reserved return slot between arrivals."""
    release = None if delay is None else WARMUP * 2 + delay * HZ
    pending = deque()
    trace = []
    peak = 0

    def finish(row, now, result, reason):
        row.update(end=now, result=result, reason=reason)

    tick = 0
    while tick < 2 * len(order) or pending:
        ready = release is not None and tick >= release
        while pending and tick - pending[0]["start"] >= TIMEOUT:
            finish(pending.popleft(), tick, "review", "timeout")
        if tick % 2 == 0 and tick // 2 < len(order):
            key = order[tick // 2]
            first = (after if ready else before)[key]
            row = {
                "item": key,
                "start": tick,
                "version": 2 if ready else 1,
                "first": first,
                "retry": "",
            }
            trace.append(row)
            if first != "new":
                finish(row, tick, first, "direct")
            elif ready:
                finish(row, tick, "review", "no_update")
            elif len(pending) >= capacity:
                finish(row, tick, "review", "overflow")
            else:
                pending.append(row)
                peak = max(peak, len(pending))
        elif tick % 2 and ready and pending:
            row = pending.popleft()
            second = after[row["item"]]
            row["retry"] = second
            finish(row, tick, "review" if second == "new" else second, "recheck")
        tick += 1
    return trace, peak


def measure(trace, peak, product):
    result = Counter()
    for r in trace:
        bad = "/test/good/" not in r["item"]
        fresh = r["item"].split("/")[0] == product
        decision = r["result"]
        result[decision] += 1
        result[r["reason"]] += 1
        result["returned_new"] += bool(r["retry"]) and fresh
        result["returned_pass_bad"] += bool(r["retry"]) and bad and decision == "good"
        result["returned_review"] += bool(r["retry"]) and decision == "review"
        result["bad_pass"] += bad and decision == "good"
        result["good_reject"] += not bad and decision == "defect"
        result["correct"] += decision == ("defect" if bad else "good")
        result["new_review"] += fresh and decision == "review"
        result["new_count"] += fresh
        result["wait_ticks"] += r["end"] - r["start"]
    names = [
        "good",
        "defect",
        "review",
        "direct",
        "recheck",
        "timeout",
        "overflow",
        "no_update",
        "returned_new",
        "returned_pass_bad",
        "returned_review",
        "bad_pass",
        "good_reject",
        "correct",
        "new_review",
        "new_count",
        "wait_ticks",
    ]
    return dict(peak=peak, **{k: result[k] for k in names})


def main():
    runs = load()
    after = runs.pop("none")
    OUT.mkdir(exist_ok=True)
    rows = []
    samples = []
    for product, before in sorted(runs.items()):
        assert set(before) == set(after)
        for mode in MODES:
            for seed in SEEDS:
                order = sequence(after, product, seed, mode)
                for delay in DELAYS:
                    for capacity in CAPACITIES:
                        trace, peak = replay(order, before, after, delay, capacity)
                        meta = {
                            "product": product,
                            "mode": mode,
                            "seed": seed,
                            "delay": "offline" if delay is None else delay,
                            "capacity": capacity,
                        }
                        first = trace[WARMUP]
                        rows.append(
                            dict(
                                **meta,
                                **measure(trace, peak, product),
                                item=first["item"],
                                initial=first["first"],
                                final=first["result"],
                                wait=first["end"] - first["start"],
                                reason=first["reason"],
                            )
                        )
                        if (
                            seed == 42
                            and mode == "burst"
                            and delay == 6
                            and capacity == 16
                        ):
                            samples.extend(
                                dict(product=product, **r)
                                for r in trace
                                if r["first"] == "new"
                            )
    for filename, table in [("trials", rows), ("examples", samples)]:
        with (OUT / (filename + ".csv")).open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
    view = Path(__file__).with_name("return_line.html")
    if view.exists():
        result = view.read_text().replace(
            "TRIAL_DATA", json.dumps(rows, separators=(",", ":"))
        )
        result = result.replace("LINE_SVG", Path("docs/return-line.svg").read_text())
        Path("artifacts").mkdir(exist_ok=True)
        (Path("artifacts") / "return-line.html").write_text(result)


if __name__ == "__main__":
    main()
