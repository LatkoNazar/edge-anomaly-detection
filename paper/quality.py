"""Generate the paper from committed experiments. Run from the repository root."""

import csv
import json

import numpy as np
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics as fonts
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas


def read(name):
    with open("benchmarks/" + name + ".csv") as f:
        return list(csv.DictReader(f))


for key, suffix in [("R", ""), ("B", "-Bold"), ("M", "Mono")]:
    fonts.registerFont(
        TTFont(key, "/usr/share/fonts/truetype/dejavu/DejaVuSans" + suffix + ".ttf")
    )
c = Canvas("paper/quality.pdf", pagesize=(595, 842))
c.setTitle("High-resolution visual inspection | MVTec AD")
c.setAuthor("Nazar Latko")
ink = "#102833"
gray = "#4B626C"
teal = "#006E61"
mint = "#E4F5EF"
red = "#AE401D"


def txt(x, y, s, size=10, font="R", color=ink, right=False):
    c.setFillColor(HexColor(color))
    c.setFont(font, size)
    (c.drawRightString if right else c.drawString)(x, 842 - y, str(s))


def rect(x, y, w, h, color):
    c.setFillColor(HexColor(color))
    c.rect(x, 842 - y - h, w, h, stroke=0, fill=1)


def para(y, s, size=10, width=505, x=45):
    for line in simpleSplit(s, "R", size, width):
        txt(x, y, line, size)
        y += size * 1.52
    return y


def title(y, s):
    txt(45, y, s, 15, "B", teal)


def page(n, tag, head):
    if n > 1:
        c.showPage()
    rect(45, 32, 24, 5, teal)
    txt(79, 39, "LINE 01   /   " + tag.upper(), 9, "M", teal)
    txt(550, 39, "MVTec AD    •    15 CATEGORIES", 9, "M", gray, True)
    txt(45, 94, head, 25, "B")
    rect(45, 793, 505, 1, "#C9D7D6")
    txt(45, 811, "NAZAR LATKO     /     EDGE ANOMALY DETECTION", 8, "M", gray)
    txt(550, 811, f"{n:02d}   /   11", 8, "M", gray, True)


def table(y, heads, rows, cols, h=24):
    for i, row in enumerate([heads] + rows):
        selected = (
            "560" in row[0]
            if heads[0] != "Profile"
            else row[0] == "Four views / geometric"
        )
        if heads[0] == "Candidate":
            selected = row[0] == "Two-scale PatchCore"
        rect(
            45,
            y,
            505,
            h,
            ink if not i else mint if selected else "#F0F4F5" if i % 2 else "#FFFFFF",
        )
        for j, v in enumerate(row):
            txt(
                cols[j],
                y + h * 0.67,
                v,
                8.4,
                "B" if not i or selected else "R" if not j else "M",
                "#FFFFFF" if not i else ink,
                j > 0,
            )
        y += h
    return y


def fmt(row, k):
    return f"{float(row[k]):.3f}"


def pct(r, k):
    return f"{100 * float(r[k]):.1f}%"


models = {r["model"]: r for r in read("quality/overall")}
baseline = {r["model"]: r for r in read("overall")}
cpu = read("quality/cpu")
large = read("quality/large")
gpu = read("quality/gpu")
with open("benchmarks/quality/browser.json") as f:
    web = json.load(f)
names = {
    "patchcore": "PatchCore",
    "student_teacher": "Student–Teacher",
    "efficientad": "EfficientAD",
}


def number(r, k):
    return float(r[k])


def percentage(r):
    return f"{100 * number(r, 'pooled'):.2f}%"


dual = read("edge/relative")
replay = read("edge/replay")
assert len(dual) == len(replay) == 1725
assert all(
    (a["product"], a["path"], a["reject"]) == (b["product"], b["path"], b["reject"])
    for a, b in zip(dual, replay)
)
timing = {
    k: np.percentile([float(r[k]) for r in replay], [50, 95, 100])
    for k in ("model_ms", "file_ms")
}
vit = {r["profile"]: r for r in read("vit/results")}
winner = "q_geometric"
vr = read("vit/replay")
best = {
    "pooled": float(vit[winner]["accuracy"]),
    "image_auc": float(vit[winner]["macro_auc"]),
    "p50": np.median([float(r["model_ms"]) for r in vr]),
}
page(1, "Quality study", "How much detail is enough?")
txt(
    45, 125, "Industrial anomaly detection across 15 MVTec AD categories", 13, "R", gray
)
txt(
    45,
    151,
    "Nazar Latko    /    Experimental report    /    Second study",
    10,
    "B",
    teal,
)
title(192, "Abstract")
para(
    218,
    "We compared three compact detectors with DINOv2 on 15 known products. Two-scale PatchCore classified 1,645 of 1,725 images correctly within a 15 MB budget. Adding two DINOv2 views raised accuracy to 96.99% (1,673 correct) and storage to 75.15 MB per product. All banks and thresholds use normal images only.",
)
rect(45, 302, 505, 92, ink)
for x, val, lab in [
    (61, percentage(best), "POOLED ACCURACY"),
    (226, fmt(best, "image_auc"), "MACRO IMAGE AUROC"),
    (392, f"{number(best, 'p50'):.2f} ms", "GPU MEDIAN"),
]:
    txt(x, 348, val, 23, "B", "#FFFFFF")
    txt(x, 371, lab, 8, "M", "#99E5CF")
title(436, "Compact models improved across all three methods")
para(
    462,
    "Image AUROC, averaged equally across categories. The light bar is the earlier 96 px run. The dark bar is the new 256 px FP32 model. Both use the same test split.",
    9.5,
)
for j, (key, label) in enumerate(names.items()):
    y = 530 + j * 54
    txt(45, y + 9, label, 10, "B")
    for dy, r, color in [
        (0, baseline[key], "#9AB5B5"),
        (16, models[key + "_fp32"], teal),
    ]:
        width = 320 * number(r, "image_auc")
        rect(165, y + dy - 6, width, 11, color)
        txt(171 + width, y + dy + 3, fmt(r, "image_auc"), 8, "M")
para(
    710,
    "The figures above describe the research hybrid (pp. 9–10). For the 15 MB brief, we recommend two-scale PatchCore for a supervised GPU pilot (pp. 8, 11). Its indexed CPU fallback meets the warm inference limit. Physical validation is pending. We examined this test set repeatedly and need independent validation.",
)
page(2, "Methods", "Fitting and calibration")
title(132, "01   Data boundaries")
para(
    155,
    "MVTec AD [1] contains 3,629 normal training images. For each product, every fifth sorted training file starting at zero was held out. This yielded 2,900 fit images and 729 calibration normals. The 1,725 test images include 1,258 defects and 467 normal products. The operator supplies the product category. Predictions are binary.",
)
title(254, "02   Compact detectors")
para(
    278,
    "The shared ImageNet ResNet-18 teacher pools stages 2 and 3 in 3 × 3 neighborhoods and concatenates their features on a 32 × 32 grid. Student–Teacher [2] predicts 384 standardized channels from RGB. The EfficientAD adaptation [3] adds a reconstruction path and a second prediction head. Its loss combines mean error, the hardest 410 local errors per batch, reconstruction and head agreement.",
)
para(
    387,
    "Both students train for 320 AdamW steps with batches of eight, seed 42, bfloat16 autocast and cosine decay from 0.002 to 0.0001. The two EfficientAD inference maps are scaled by mean fit errors. PatchCore [4] normalizes each stage and selects 1,024 representatives from up to 49,152 patches using farthest-first search in 64 projected dimensions.",
)
title(505, "03   GPU reference")
para(
    530,
    "DINOv2 ViT-S/14 [5] supplies normalized tokens from blocks 8 and 12. Each normal image contributes a fixed count of randomly selected tokens with seed 42. The bank holds up to 32,768 vectors at 448 px and 65,536 at 560 px. A query receives the sum of two cosine distances to its closest concatenated reference. Both runs use FP16 on CUDA.",
)
title(646, "04   Decision rule")
para(
    671,
    "All variants smooth maps using 3 × 3 averaging. We resize the 40 × 40 reference map to 32 × 32. Each location is weighted by the square root of twice the global mean error divided by the sum of local and global mean errors on calibration normals. The average of the four largest weighted values is compared with the 95th percentile of the normal scores. Calibration never uses test labels.",
    9.5,
)
page(3, "Results", "Quality and inference time")
para(
    132,
    "Each quality metric except accuracy averages categories equally. Accuracy and timing pool all 1,725 test images. Image and Pixel denote AUROC. Timing is in milliseconds.",
    9.5,
)
rows = []
for k, n in names.items():
    for mode in ["fp32", "int8", "gpu"]:
        r = models[k + "_" + mode]
        rows.append(
            [
                n + " " + ("CUDA" if mode == "gpu" else mode.upper()),
                fmt(r, "image_auc"),
                fmt(r, "pixel_auc") if r["pixel_auc"] else "—",
                fmt(r, "f1"),
                percentage(r),
                f"{number(r, 'p50'):.2f}",
                f"{number(r, 'p95'):.2f}",
            ]
        )
for k, n in [("dino_gpu", "DINOv2 448"), ("large_gpu", "DINOv2 560")]:
    r = models[k]
    rows.append(
        [
            n,
            fmt(r, "image_auc"),
            fmt(r, "pixel_auc"),
            fmt(r, "f1"),
            percentage(r),
            f"{number(r, 'p50'):.2f}",
            f"{number(r, 'p95'):.2f}",
        ]
    )
table(
    180,
    ["Detector", "Image", "Pixel", "F1", "Accuracy", "p50", "p95"],
    rows,
    [53, 240, 291, 346, 426, 485, 540],
    24,
)
para(
    493,
    "CPU runs used ONNX Runtime, one thread per model on Ryzen 5 6600H. CUDA runs used RTX 3050 Laptop, FP32 for compact models and FP16 for the references. CPU timing covers graph execution. GPU timing includes tensor transfer and synchronized output. Neither includes image decoding, UI or the final calibrated decision. Concurrent workloads can affect timings.",
    9.4,
)
title(610, "What fits the edge budget?")
para(
    635,
    "Compact INT8 graphs quantize convolution weights per channel with reduced range, unsigned activations and 16 fit frames. Retrieval stays in floating point. The 256 px PatchCore graph falls from about 13 MB to 4.5 MB, but does not reach 2× acceleration. Its image AUROC changes by less than 0.001.",
)
para(
    728,
    "The 560 px reference exceeds 15 MB. Its FP16 memory bank alone uses about 96 MiB. It is a quality reference for a GPU workstation, separate from the browser models.",
    9.5,
)
page(4, "Error analysis", "Which products still fail?")
para(
    131,
    "Compact columns give image AUROC in FP32. The final three columns show DINOv2 560 accuracy, missed defects (FN) and false rejects (FP).",
    9.5,
)
rows = []
for r in sorted(large, key=lambda r: r["category"]):
    data = {a["model"]: a for a in cpu if a["category"] == r["category"]}
    rows.append(
        [r["category"].replace("_", " "), r["n"]]
        + [fmt(data[k + "_fp32"], "image_auc") for k in names]
        + [pct(r, "accuracy"), r["misses"], r["false_rejects"]]
    )
table(
    178,
    ["Category", "N", "PC", "ST", "EAD", "560 acc.", "FN", "FP"],
    rows,
    [53, 182, 236, 291, 348, 433, 489, 541],
    23,
)
para(
    574,
    "PC = PatchCore. ST = Student–Teacher. EAD = EfficientAD adaptation. Test masks were resized to 96 × 96 by nearest neighbor and score maps by bilinear interpolation for comparability with the original localization study.",
    9,
)
title(650, "Screws account for most missed defects")
para(
    676,
    "Of 39 missed defects, 23 were screws and nine were capsules. Thirteen of 45 false rejects came from carpet. A single pooled number can conceal both failure modes. The next validation should separate product orientation from defect size and use new camera data before choosing production thresholds.",
)
page(5, "Validation", "What the evidence supports")
title(137, "01   Browser agreement")
para(
    162,
    "The online station compares all three 256 px models on the same frame. A local Chromium test covered 15 categories × 12 samples × 3 models × 2 precisions. All 1,080 binary decisions matched their native CPU counterparts. Floating-point scores can differ. The sample set is for implementation checks and does not replace the full evaluation.",
)
rows = []
for key, name in names.items():
    vals = [
        [s["ms"] for s in web if s["kind"] == key and s["mode"] == m]
        for m in ["fp32", "int8"]
    ]
    rows.append([name] + [f"{np.percentile(v, q):.1f}" for v in vals for q in [50, 95]])
table(
    265,
    ["Browser session", "FP32 p50", "FP32 p95", "INT8 p50", "INT8 p95"],
    rows,
    [54, 271, 360, 450, 541],
    24,
)
para(
    387,
    "Browser timing includes tensor conversion and session execution on preloaded images. It excludes model downloads and rendering. Use the 96 px profile for live video. The camera test used a synthetic source. No physical camera or industrial board was evaluated.",
    9.5,
)
title(477, "02   Interpretation")
para(
    502,
    "The 560 px run exceeded 95% pooled accuracy by only two additional correct decisions above the minimum of 1,639. These are exploratory comparisons on a previously examined test set. No independent deployment sample confirms the result. Page 7 evaluates a separate defect classifier.",
    9.5,
)
title(608, "References and reproduction")
for i, (name, url) in enumerate(
    [
        (
            "[1] Bergmann et al. MVTec AD, CVPR 2019",
            "https://www.mvtec.com/research-teaching/datasets/mvtec-ad",
        ),
        (
            "[2] Bergmann et al. Uninformed Students, CVPR 2020",
            "https://arxiv.org/abs/1911.02357",
        ),
        (
            "[3] Batzner et al. EfficientAD, WACV 2024",
            "https://arxiv.org/abs/2303.14535",
        ),
        (
            "[4] Roth et al. Towards Total Recall in Industrial Anomaly Detection, CVPR 2022",
            "https://arxiv.org/abs/2106.08265",
        ),
        ("[5] Oquab et al. DINOv2, 2023", "https://arxiv.org/abs/2304.07193"),
        (
            "Evaluation scripts, model definitions and per-image measurements",
            "https://github.com/LatkoNazar/edge-anomaly-detection/tree/master/quality",
        ),
        (
            "Open the inspection station",
            "https://latkonazar.github.io/edge-anomaly-detection/",
        ),
    ]
):
    y = 630 + i * 21
    txt(45, y, name, 9, "R", teal)
    c.linkURL(url, (45, 840 - y, 540, 854 - y))
page(6, "Deployment experiment", "How much speed does INT8 buy?")
para(
    136,
    "We repeated the CPU comparison with a fixed four-thread budget. Edge retains the first 704 of 1,024 farthest-first reference vectors. The ONNX graph stores this bank in INT8 and dequantizes it for matching. Convolutions use static quantization. We pruned reference vectors only, leaving network channels intact.",
)
runs = read("edge/runs")
small = read("edge/small")
times = [float(x["ms"]) for x in small]
acc = np.mean([x["reject"] == x["defect"] for x in small])
rows = []
for name, row in zip(["FP32 256 / 1", "FP32 256 / 4", "Edge 256 / 4"], runs):
    rows.append(
        [
            name,
            f"{int(row['bytes']) / 1e6:.2f}",
            f"{float(row['accuracy']):.2%}",
            *[f"{float(row[k]):.2f}" for k in ("p50", "p95", "maximum")],
        ]
    )
rows.append(
    [
        "Edge 192 / 4",
        f"{max(int(r['bytes']) for r in small) / 1e6:.2f}",
        f"{acc:.2%}",
        *[f"{t:.2f}" for t in np.percentile(times, [50, 95, 100])],
    ]
)
table(
    213,
    ["Graph / threads", "MB", "Accuracy", "p50 ms", "p95 ms", "Max ms"],
    rows,
    [55, 197, 255, 340, 415, 485],
)
para(
    356,
    "Ryzen 5 6600H, ONNX Runtime CPU, batch one, five warm-ups, 1,725 test images. MB is the largest single-product graph in decimal units, excluding postprocessing, the optional classifier and runtime. The 192 px trial bilinearly downsamples the 256 px inputs and rebuilds a 24 × 24 feature grid. Both sizes use seed 42 and separate normal calibration.",
    9,
)
title(448, "A smaller graph does not imply a proportional speedup")
para(
    475,
    "At 256 px the graph shrank 4.05×. The median fell by a factor of 1.30 at equal thread count. Comparing with a single FP32 thread would exaggerate this effect. At 192 px, combined changes produced a 2.34× speedup over four-thread FP32 at 256 px, but lost 3.83 percentage points. Neither configuration met all targets.",
)
title(579, "Lighting changes the error balance")
table(
    601,
    ["RGB multiplier", "Accuracy", "Misses", "False rejects"],
    [
        [k, f"{float(r['accuracy']):.2%}", r["misses"], r["false_alarms"]]
        for k, r in zip(["1.0", "0.8", "1.2"], runs[2:])
    ],
    [56, 255, 367, 532],
    21,
)
para(
    710,
    "RGB intensities were scaled and clipped before normalization with the original threshold fixed. Brightening increased pooled accuracy while almost doubling false rejects. At nominal exposure, precision was 93.97%, recall 89.27% and F1 91.56%. A controlled physical camera test is still required.",
    9,
)
page(7, "Limits and operating procedure", "What can the line decide?")
title(145, "01   Is the selected product defective?")
para(
    172,
    "The operator selects a product before inspection. The station compares the average of the four largest weighted patch distances with the 95th percentile on held-out normal images. A heatmap and box locate suspicious regions. The displayed percentile ranks a score against normal examples. It cannot establish the probability of a defect.",
)
title(275, "02   Which defect is visible?")
para(
    301,
    "A separate CNN took 128 px RGB and an anomaly map. We trained it for 20 epochs on 3,840 synthetic examples derived from fit normals (seed 42). We grouped real labels by hand for evaluation. These broad families do not identify individual production fault codes.",
)
table(
    367,
    ["True family", "Defects", "Correct within family"],
    [
        [r["group"].capitalize(), r["n"], f"{float(r['accuracy']):.2%}"]
        for r in read("edge/family_metrics")[1:5]
    ],
    [56, 292, 532],
    21,
)
para(
    497,
    "Across 1,163 mapped defects the classifier achieved 31.21% accuracy and 0.190 macro F1. Including 467 good frames and the detector gate gave 43.31% joint accuracy. We excluded 95 unmapped faults. Predictions are advisory only. A deployment needs independent, labeled real defects, especially spots and changes in surface finish.",
)
title(603, "03   What if products are mixed?")
para(
    632,
    "A separate replay grouped 2,900 shuffled normal images into 15 product groups. It assumed clean examples. In an incremental DINOv2 experiment, severe damage made 44 known defective items look unfamiliar. A new product and a damaged known product can both disagree with most reference patches.",
)
para(
    715,
    "Use a line recipe or barcode to choose the bank. Hold uncertain items for review. Validate new normal references and thresholds separately before switching versions. No automatic enrollment or remote model is required for inspection.",
)

page(8, "Two-scale PatchCore", "One encoder, two views")
para(
    134,
    "A frozen ResNet-18 processes a 256 px full frame and a 640 px detail view. For screws we rotate the long axis horizontally, place the head on the right and crop to 960 × 320. Capsules use a central 800 × 480 view. With seed 42 we sample up to 28,672 detail references across fit images and reuse the 1,024-vector context coreset.",
)
title(232, "Combining evidence")
para(
    258,
    "We exclude three detail border cells and one context border cell. Each weighted top-four score is divided by its nominal median. For the five textures, we also divide by the ratio of current to nominal median patch distance. This can hide surface-wide defects. The final score is the Euclidean norm of the two scale scores.",
)
para(
    346,
    "Each calibration image is scored with statistics fitted to the other calibration images of its product. We take the 95th percentile of these scores, then estimate final statistics on all calibration normals. Test labels enter evaluation only. Error analysis informed design choices across runs.",
)
table(
    420,
    ["Experiment", "Correct / 1,725", "Accuracy"],
    [
        [label, f"{k:,}", f"{k / 1725:.2%}"]
        for label, k in [
            ("Edge 256", 1518),
            ("Two views", 1632),
            ("Clipped mean correction", 1636),
            ("With cross-fitted calibration", 1638),
            ("Cross-fitting and median correction", 1645),
        ]
    ],
    [54, 406, 533],
    21,
)
title(581, "Replay from saved weights")
para(
    608,
    "The maximum 14.284 MB per product includes the CNN, both banks and calibration. INT8 convolution weights and descriptors expand for FP16 execution on RTX 3050 Laptop. The replay matched all 1,725 decisions. Of 1,258 defects, 38 passed. Of 467 normals, 42 failed, including 12 carpets. Precision was 96.67%, recall 96.98% and F1 96.83%.",
    9.5,
)
table(
    682,
    ["Batch one, five warm-ups", "p50 ms", "p95 ms", "Max ms"],
    [
        [label, *[f"{v:.2f}" for v in timing[k]]]
        for k, label in [
            ("model_ms", "CUDA including transfers"),
            ("file_ms", "PNG to decision"),
        ]
    ],
    [55, 347, 438, 535],
    21,
)
para(
    767,
    "File time excludes model load, camera acquisition, display and sorting hardware. See quality/dual.md.",
    8.5,
)

paired = {(r["profile"], r["product"]): r for r in read("vit/paired")}
page(9, "DINOv2 study", "Does a transformer help?")
para(
    132,
    "We tested 17 profiles with the same normal split and the same 95th-percentile rule. Recomputing each calibration score without that sample in its reference statistics cost three correct decisions at 560 px. Combining the original 448 and 560 px scores with relative texture correction gained one over 560 px alone.",
)
title(222, "From a single view to four scores")
para(
    248,
    "For the compressed model, we extract tokens from blocks 8 and 12 and store up to 16,384 context and 32,768 detail vectors. The context view is 448 px. The second view is 672 px, except for aligned screws (1,008 × 336) and cropped capsules (840 × 504). Linear and patch embedding weights use one INT8 scale per output channel. Banks use one scale per vector. Inference uses CUDA FP16.",
    9.6,
)
para(
    337,
    "We normalize each view by its nominal median and use the texture correction on page 8 where marked relative. The hybrid adds both PatchCore views. Its final rule takes the geometric mean of all four normalized scores before calibration. A change of resolution, framing and bank size accompanies quantization.",
    9.6,
)
rows = []
for k, label in [
    ("560", "Original 560"),
    ("560_loo", "560 cross-fitted"),
    ("pair_relative", "448 + 560 relative"),
    ("q_detail", "Detail"),
    ("q_detail_relative", "Detail relative"),
    ("q_pair", "Two DINOv2 views"),
    ("q_detail_hybrid", "Detail + PatchCore"),
    ("q_hybrid", "Four views / Euclidean"),
    ("q_geometric", "Four views / geometric"),
]:
    r = vit[k]
    rows.append(
        [
            label,
            f"{float(r['accuracy']):.2%}",
            fmt(r, "macro_auc"),
            r["misses"],
            r["false_rejects"],
        ]
    )
table(
    410,
    ["Profile", "Accuracy", "AUROC", "Misses", "False rejects"],
    rows,
    [55, 285, 356, 428, 536],
    22,
)
title(668, "What changed at the decision threshold?")
para(
    695,
    "Two DINOv2 views had the highest macro AUROC, 0.9922. The best DINOv2-only accuracy was 95.83% with a single relative detail score. The four-view geometric mean reached 97.26% precision, 98.65% recall and 97.95% F1. It gained just one decision over Euclidean fusion. The full profile table is in benchmarks/vit/results.csv.",
    9.5,
)
page(10, "Error audit", "Which products benefited?")
para(
    134,
    "Correct decisions on the same test frames. PC is two-scale PatchCore. DINO is the single relative detail score. The last two columns count PatchCore errors fixed by the hybrid and correct decisions lost. The product selector is supplied in all cases.",
)
rows = []
for cat in sorted({r["product"] for r in dual}) + ["all"]:
    r = paired[winner, cat]
    rows.append(
        [
            cat.replace("_", " ").title(),
            r["images"],
            r["base_correct"],
            paired["q_detail_relative", cat]["correct"],
            r["correct"],
            r["fixed"],
            r["regressed"],
        ]
    )
table(
    197,
    ["Product", "Frames", "PC", "DINO", "Hybrid", "Fixed", "Lost"],
    rows,
    [54, 212, 274, 340, 412, 476, 536],
    19,
)
title(557, "A gain of 28 decisions")
para(
    583,
    "The hybrid corrected 37 errors and introduced nine. Both detectors missed or falsely rejected the same 43 items. Ten of 35 hybrid false rejects were carpets. Five screws and five pills accounted for ten of its 17 missed defects. The test set guided development. These results need independent validation.",
    9.5,
)
assert len(vr) == 1725 and all(r["profile"] == winner for r in vr)
table(
    654,
    ["Hybrid, RTX 3050 Laptop", "p50 ms", "p95 ms", "Max ms"],
    [
        [
            label,
            *[
                f"{q:.2f}"
                for q in np.percentile([float(r[k]) for r in vr], [50, 95, 100])
            ],
        ]
        for label, k in [
            ("Models + transfers", "model_ms"),
            ("PNG to decision", "file_ms"),
        ]
    ],
    [55, 347, 438, 535],
    20,
)
para(
    739,
    "Batch one after five warm-ups per product. Other disk activity overlapped replay. All PNG-to-decision times exceeded 100 ms. Camera and actuator times are excluded.",
    9,
)

prod = read("edge/production")


def latencies(key):
    return np.percentile(
        [float(x["model_ms"]) for x in prod if x["run"] == key], [50, 95, 100]
    )


fp, half, cpu_dual = map(latencies, ("cuda32", "cuda16", "cpu32"))
indexed = read("edge/indexed")
assert len(indexed) == 1725
cpu_times = np.array([float(r["model_ms"]) for r in indexed])
pairs = {(r["product"], r["path"]) for r in prod if r["run"] == "cpu32"}
paired_cpu = np.percentile(
    [float(r["model_ms"]) for r in indexed if (r["product"], r["path"]) in pairs],
    [50, 95, 100],
)
ratio = fp[0] / half[0]
page(11, "Deployment decision", "Which model should run on the line?")
rect(45, 120, 505, 86, mint)
txt(57, 142, "PatchCore Dual   /   One bundle for GPU and CPU", 12, "B", teal)
para(
    161,
    "Select a known product and warm the model. Compare decisions with existing inspection before enabling sorting. The GlobalLogic brief sets a 15 MB limit. We apply it to one product including its reference banks.",
    9.2,
    478,
    57,
)
title(242, "One configuration must meet all targets")
table(
    263,
    ["Candidate", "Accuracy", "MB", "GPU ms", "CPU ms", "Role"],
    [
        [
            "Two-scale PatchCore",
            "95.36%",
            "14.28",
            "22.63",
            f"{np.median(cpu_times):.2f}",
            "Pilot",
        ],
        ["Edge 256 INT8", "88.00%", "3.14", "—", "7.61", "CPU demo"],
        ["DINOv2 detail", "95.83%", "60.87", "—", "—", "Research"],
        ["Four-view hybrid", "96.99%", "75.15", "72.39", "—", "Accuracy"],
    ],
    [55, 242, 296, 365, 430, 539],
    22,
)
para(
    393,
    "Model medians, batch one. A dash means no separate timing. Dual uses indexed search on CPU. Edge size covers its ONNX graph. Other sizes count the largest loaded product’s files. The two-scale and transformer models store INT8 weights and banks and compute in FP16 on CUDA. The size limit does not bound RAM.",
    8.8,
)
title(463, "Paired timings on 75 images")
table(
    482,
    ["Same weights and banks", "p50 ms", "p95 ms", "Max ms"],
    [
        [label, *[f"{value:.2f}" for value in data]]
        for label, data in [
            ("RTX 3050 Laptop / FP32", fp),
            ("RTX 3050 Laptop / FP16", half),
            ("Ryzen 5 6600H / exhaustive FP32", cpu_dual),
            ("Ryzen 5 6600H / indexed FP32", paired_cpu),
        ]
    ],
    [55, 340, 430, 535],
    20,
)
para(
    604,
    f"On the same five images per product, GPU FP16 was {ratio:.3f}× faster than FP32. Five products fell below 2× individually. The CPU speedup was {cpu_dual[0] / paired_cpu[0]:.2f}× across separate runs. All 75 decisions agreed. Both controls expand the same INT8 weights. The measured gains come from precision or search changes.",
    9.2,
)
title(674, "What changes in operation?")
para(
    696,
    "On all 1,725 frames, six CPU threads gave 143.53 ms p95 and 178.65 ms maximum after warm-up. Reading PNGs pushed 41 totals to at least 200 ms. We probe six of 512 groups, then rescan eight peak neighborhoods. CPU missed 40 defects and rejected 40 good parts. Four decisions changed versus CUDA. Precision, recall and F1 were each 96.82%.",
    9.1,
)
para(
    755,
    "On virtual 60 FPS input, indexed CUDA delivered 58.12 updates/s versus 34.97 for full search. Rescanning within 5% of the threshold preserved all 1,725 GPU decisions (14.03 ms median model time). The table above uses full search. Physical validation remains open.",
    9.1,
)
c.save()
