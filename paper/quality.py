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
    txt(550, 811, f"{n:02d}   /   05", 8, "M", gray, True)


def table(y, heads, rows, cols, h=24):
    for i, row in enumerate([heads] + rows):
        selected = "560" in row[0]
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


best = models["large_gpu"]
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
    "A 96-pixel pilot met the latency budget but missed small defects. We reworked three compact approaches at 256 pixels and added two DINOv2 retrieval references for a laptop GPU. All models learn category-specific normality without defect labels. The largest reference correctly classified 1,641 of 1,725 held-out images.",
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
    "The 95% result is specific to DINOv2 at 560 px. The best compact FP32 model reached 88.52% pooled accuracy. Resolution, representation, bank size and scoring changed together. These comparisons evaluate pipelines rather than isolated architectural effects.",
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
    "The 560 px run exceeded 95% pooled accuracy by only two additional correct decisions above the minimum of 1,639. These are exploratory comparisons on a previously examined test set. No independent deployment sample confirms the result. Defect subtype identification remains outside the binary experiment.",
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
c.save()
