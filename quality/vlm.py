"""Opt-in OpenRouter pilot. Sends only public MVTec images and fixed questions."""

import base64
import csv
import io
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from quality.cache import CATS, ROOT

MODEL = "google/gemini-decision-2"
URL = "https://openrouter.ai/api/v1/decisions"
REPORT = Path("benchmarks/decisions")
CACHE = Path("artifacts/decisions")
QUESTIONS = {
    "identity": {
        "type": "choice",
        "instructions": "Does the last image show the same product type or material as the first two reference images? Ignore damage, missing parts, pose and surface defects when judging identity.",
        "criteria": {
            "same": "Same product family even if badly damaged.",
            "different": "Different product type or material.",
            "unsure": "Insufficient evidence.",
        },
    },
    "condition": {
        "type": "choice",
        "instructions": "Inspect the last image for visible manufacturing defects, breakage, wrong placement, scratches, missing parts, discoloration or contamination. A different product type alone is NOT a defect. If unrelated to the references, use only its own visible evidence.",
        "criteria": {
            "damaged": "Visible defect or damage.",
            "clear": "No visible defect.",
            "unsure": "Image or reference insufficient to judge.",
        },
    },
}


def cases():
    with open("benchmarks/online/predictions.csv") as f:
        data = list(csv.DictReader(f))
    rows = [
        ("known_alert", r)
        for r in data
        if r["hidden"] == "none" and r["decision"] == "new"
    ]
    rng = random.Random(42)
    for cat in sorted(CATS):
        for group, hidden, good in [
            ("unknown_good", cat, True),
            ("unknown_bad", cat, False),
            ("known_control", "none", True),
        ]:
            pool = sorted(
                [
                    r
                    for r in data
                    if r["hidden"] == hidden
                    and r["category"] == cat
                    and r["path"].startswith("test/good/") == good
                ],
                key=lambda r: r["path"],
            )
            rows.append((group, rng.choice(pool)))
    return rows


def photo(path):
    buf = io.BytesIO()
    with Image.open(path) as im:
        im.convert("RGB").resize((512, 512), Image.Resampling.LANCZOS).save(
            buf, "JPEG", quality=94
        )
    return {
        "type": "image_url",
        "image_url": {
            "url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        },
    }


def request(r):
    ref = ROOT / r["nearest"] / "train/good"
    state = [
        "Two normal reference images for the nearest known product:",
        photo(ref / "001.png"),
        photo(ref / "002.png"),
        "Candidate image to assess:",
        photo(ROOT / r["category"] / r["path"]),
    ]
    body = json.dumps({"model": MODEL, "state": state, "questions": QUESTIONS}).encode()
    req = urllib.request.Request(
        URL,
        body,
        {
            "Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"],
            "Content-Type": "application/json",
        },
    )
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=40) as response:
            data = json.load(response)
    except urllib.error.HTTPError as exc:
        print("HTTP", exc.code)
        raise SystemExit(1) from None
    elapsed = time.perf_counter() - start
    if not data.get("model", "").startswith(MODEL):
        raise ValueError("unexpected model")
    return {
        "model": data["model"],
        "answers": data["answers"],
        "usage": data.get("usage", {}),
        "seconds": elapsed,
    }


def action(identity, condition):
    if condition == "damaged":
        return "isolate_damage"
    if identity == "different" and condition == "clear":
        return "candidate_only"
    return "review"


def run(n):
    CACHE.mkdir(parents=True, exist_ok=True)

    def process(pair):
        i, (_, r) = pair
        path = CACHE / f"{i}.json"
        if not path.exists():
            result = request(r)
            path.write_text(json.dumps(result))
            print(i, round(result["seconds"], 2), flush=True)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(process, enumerate(cases()[:n])))


def export():
    rows = []
    for i, (group, r) in enumerate(cases()):
        data = json.loads((CACHE / f"{i}.json").read_text())
        answers = data["answers"]
        ident = answers["identity"].get("choice", "unsure")
        condition = answers["condition"].get("choice", "unsure")
        row = {
            "group": group,
            "product": r["category"],
            "path": r["path"],
            "reference": r["nearest"],
            "truth_identity": "different" if group.startswith("unknown") else "same",
            "truth_condition": "clear"
            if r["path"].startswith("test/good/")
            else "damaged",
            "identity": ident,
            "condition": condition,
            "action": action(ident, condition),
            "seconds": round(data["seconds"], 4),
            "usd": data["usage"].get("cost"),
            "model": data["model"],
        }
        for key in QUESTIONS:
            for label in QUESTIONS[key]["criteria"]:
                row["p_" + key + "_" + label] = (
                    answers[key].get("probabilities", {}).get(label)
                )
        rows.append(row)
    REPORT.mkdir(exist_ok=True, parents=True)
    with (REPORT / "pilot.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    if "--send" in sys.argv:
        run(int(sys.argv[-1]))
    elif "--export" in sys.argv:
        export()
    else:
        print("Use --send N for paid requests or --export to tabulate the local cache.")
