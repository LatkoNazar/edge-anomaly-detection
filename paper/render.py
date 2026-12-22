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


models = {r["model"]: r for r in read("overall")}
details = read("categories")
pc = models["patchcore_rebuilt"]
base = models["patchcore"]
with open("benchmarks/browser.json") as f:
    web = json.load(f)
gpu = read("gpu")
assert len(gpu) == 1725
for key, suffix in [("R", ""), ("B", "-Bold"), ("M", "Mono")]:
    fonts.registerFont(
        TTFont(key, "/usr/share/fonts/truetype/dejavu/DejaVuSans" + suffix + ".ttf")
    )
c = Canvas("paper/inspection.pdf", pagesize=(595, 842))
c.setTitle("Visual inspection at the edge | MVTec AD")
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
        selected = "rebuilt" in row[0]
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


page(1, "Research report", "Visual inspection at the edge")
txt(
    45,
    123,
    "Distillation, patch retrieval and INT8 deployment on a laptop",
    13,
    "R",
    gray,
)
txt(45, 150, "Nazar Latko    /    Reproducible technical report", 10, "B", teal)
title(191, "Abstract")
para(
    216,
    "Can a compact detector reject damaged products fast enough for a sorting line? We compare Student–Teacher, an EfficientAD adaptation and PatchCore on all 15 MVTec AD categories. Each approach learns from normal images only. We evaluate 150 category-specific exports on 1,725 held-out images and repeat PatchCore calibration for browser inference.",
)
rect(45, 302, 505, 92, ink)
for x, val, lab in [
    (61, "0.855", "FP32 IMAGE AUROC"),
    (229, f"{float(pc['p50_ms']):.2f} ms", "INT8 CPU MEDIAN"),
    (393, pct(pc, "pooled_accuracy"), "INT8 ACCURACY"),
]:
    txt(x, 348, val, 23, "B", "#FFFFFF")
    txt(x, 371, lab, 8, "M", "#99E5CF")
title(434, "What changes after quantization?")
para(
    460,
    "For PatchCore, comparing quantized queries to the original feature bank produced a macro F1 of 0.665. Rebuilding that bank from INT8 features raised F1 to 0.756. Image AUROC changed from 0.836 to 0.834. The benefit depends on both the category and the metric.",
)
for i, (name, caption) in enumerate(
    [
        ("input", "Input"),
        ("student-teacher", "Student–Teacher"),
        ("efficientad", "EfficientAD"),
        ("patchcore", "PatchCore"),
    ]
):
    x = 45 + 129 * i
    c.drawImage("docs/" + name + ".png", x, 842 - 652, 116, 116)
    txt(x, 668, caption, 9, "B")
para(
    693,
    "Figure 1. FP32 maps for bottle / broken_small / 000. Orange shows anomaly scores relative to each model’s threshold. Resized images and overlays derived from MVTec AD, MVTec Software GmbH, CC BY-NC-SA 4.0.",
    9,
)
para(
    752,
    "The measured latency fits the laptop budget. Classification accuracy remains below the 95% target. The system is a research prototype.",
    10,
)
page(2, "Experiment", "Experimental design")
title(132, "01   Data and calibration")
para(
    157,
    "MVTec AD [1] supplies 3,629 normal training images and 1,725 test images, including 1,258 defects. For each category we reserve every fifth sorted training file starting at index zero. This yields 2,900 fit images and 729 held-out normals. We train a separate detector for each category. RGB inputs are resized to 96 × 96 and normalized with ImageNet statistics.",
)
para(
    246,
    "We resize each score map bilinearly to input resolution. The maximum score is compared with the 95th percentile of held-out normal maxima for that export. Scores above the threshold trigger a reject. No defect labels enter training, memory selection or threshold fitting.",
)
title(330, "02   Three compact implementations")
para(
    354,
    "Student–Teacher [2]. A single student regresses 384 standardized channels from a frozen PDN-S teacher. The anomaly map averages squared residuals over channels. We omit ensemble uncertainty.",
)
para(
    420,
    "EfficientAD variant [3]. A second head predicts autoencoder features. Training combines the largest 1% of teacher residuals with reconstruction and agreement losses. The final map averages the local and global errors scaled by their fit-set 99th percentiles. The compact decoder omits auxiliary natural-image penalty training.",
)
para(
    509,
    "PatchCore variant [4]. ResNet-18 layers 2 and 3 supply pooled descriptors on a 12 × 12 grid. Greedy farthest-first selection in a Gaussian projection to 32 dimensions retains 256 reference patches. Inference uses exact Euclidean distances in 384 dimensions without neighborhood reweighting.",
)
title(611, "03   Precision and training budget")
para(
    636,
    "Both students use Adam for 12 epochs at 0.002, batches of eight and seed 42. Bottle reused the CPU pilot. Other students trained on CUDA. FP16 retains float inputs and outputs. Static QDQ quantizes Conv nodes with signed per-channel weights and activation ranges from 32 fit images. Memory search remains floating point.",
)
para(
    739,
    "The rebuilt INT8 variant reselects the bank in the deployed feature space. This also changes the projection draw, so the comparison measures both changes together.",
    9,
)
page(3, "Measurements", "Accuracy, localization and cost")
para(
    132,
    "Each category contributes equally to quality metrics. Times pool individual observations from all 1,725 test images per export. Size is mean serialized ONNX size in MiB.",
)
names = {
    "student_teacher": "Student–Teacher",
    "efficientad": "EfficientAD",
    "patchcore": "PatchCore",
}
rows = []
for key, label in names.items():
    for suffix, bit in [("", "FP32"), ("_fp16", "FP16"), ("_int8", "INT8")] + (
        [("_rebuilt", "rebuilt")] if key == "patchcore" else []
    ):
        r = models[key + suffix]
        rows.append(
            [label + " " + bit]
            + [fmt(r, k) for k in ["image_auc", "pixel_auc", "aupro", "f1"]]
            + [f"{float(r[k]):.2f}" for k in ["p50_ms", "p95_ms", "size_mib"]]
        )
table(
    185,
    ["Model", "Image", "Pixel", "AUPRO", "F1", "p50 ms", "p95 ms", "MiB"],
    rows,
    [53, 224, 275, 333, 380, 441, 502, 542],
    25,
)
para(
    484,
    "Image and Pixel are AUROC. AUPRO integrates mean overlap of equally weighted eight-connected defect regions up to a background false-positive rate of 0.30, divided by 0.30. Tiny defects can disappear during nearest-neighbor mask resizing.",
    9,
)
title(561, "Operating point of rebuilt PatchCore")
para(
    588,
    f"At the locked thresholds, mean precision was {pct(pc, 'precision')} and recall was {pct(pc, 'recall')}. Equal-category accuracy was {pct(pc, 'accuracy')}. Pooling all images instead yielded {pct(pc, 'pooled_accuracy')}. Rejecting every image would score 72.9% on this defect-heavy split while rejecting every normal product. AUROC measures ranking across thresholds.",
)
title(677, "Measurement boundary")
para(
    702,
    "ONNX Runtime 1.32.0 used one CPU inference thread per process on a Ryzen 5 6600H. Three evaluation workers ran concurrently with other workloads. Timing includes map interpolation after warm-up and excludes file decoding and UI. Tail latency reflects contention. Repeat on an isolated host before deployment.",
    9.5,
)
page(4, "Category study", "Where the detector fails")
para(
    132,
    "Image AUROC for the three FP32 baselines and both INT8 retrieval variants. The final columns count false rejects (FP) and missed defects (FN) for rebuilt INT8.",
)
cats = sorted({r["category"] for r in details})
rows = []
for cat in cats:
    data = {r["model"]: r for r in details if r["category"] == cat}
    r = data["patchcore_rebuilt"]
    rows.append(
        [cat.replace("_", " "), r["n"]]
        + [
            fmt(data[k], "image_auc")
            for k in [*names, "patchcore_int8", "patchcore_rebuilt"]
        ]
        + [r["fp"], r["fn"]]
    )
table(
    187,
    ["Category", "N", "ST", "EAD", "PC", "INT8", "Rebuilt", "FP", "FN"],
    rows,
    [53, 184, 235, 289, 342, 399, 468, 506, 542],
    23,
)
para(
    576,
    "ST = Student–Teacher. EAD = EfficientAD adaptation. PC = PatchCore. INT8 uses the FP32 bank. Rebuilt uses the INT8 feature space.",
    9,
)
title(641, "Why one category can mislead")
para(
    666,
    "Bottle improved from 0.896 to 0.994 AUROC after the rebuild. Grid dropped from 0.577 to 0.542. Low-resolution patches can lose fine texture, and a maximum over patches can amplify isolated background errors. Testing larger feature grids would help distinguish these explanations.",
)
para(
    750,
    "The category is supplied by the operator. Decisions are binary. Naming the specific defect would require a separate classification experiment.",
    9,
)
page(5, "Deployment", "Latency and acceptance checks")
gpu_ms = np.array([float(r["ms"]) for r in gpu])
browser = np.array([r["ms"] for r in web["results"] if r["mode"] == "int8"])
rows = []
for name, t in [
    ("Native CPU · INT8 rebuilt", None),
    ("RTX 3050 Laptop · FP32", gpu_ms),
    ("Chromium WASM · INT8", browser),
]:
    vals = (
        [float(pc[k]) for k in ["p50_ms", "p95_ms", "max_ms"]]
        if t is None
        else np.percentile(t, [50, 95, 100])
    )
    rows.append(
        [name, "1725" if t is None else str(len(t))] + [f"{v:.2f}" for v in vals]
    )
table(
    126,
    ["Runtime", "N", "p50 ms", "p95 ms", "Max ms"],
    rows,
    [53, 306, 386, 464, 542],
    25,
)
para(
    252,
    "GPU timing uses PyTorch FP32 with host-to-device transfer, synchronized output and resize. Browser measurements time the ONNX session on 12 samples per category. Browser and native INT8 use separate feature banks and thresholds because their kernels yield different features. These measurements cover different execution boundaries.",
    9.5,
)
title(345, "What passed the brief?")
para(
    370,
    f"CPU and GPU median latencies fall below 200 ms and 100 ms respectively. Rebuilt PatchCore uses {float(pc['size_mib']) * 1.048576:.2f} MB, below 15 MB. The median CPU speed ratio is {float(base['p50_ms']) / float(pc['p50_ms']):.2f}× against FP32, short of 2×. Storage shrank {float(base['size_mib']) / float(pc['size_mib']):.2f}× against a 4× goal. The 95% accuracy target remains unmet.",
)
para(
    459,
    f"With a synthetic 30 FPS camera, the browser processed {web['live']['fps']:.1f} frames/s over five seconds. A physical camera, lighting shifts, industrial triggers and target boards remain untested. The conveyor is a paced replay of measured decisions. It does not measure belt throughput.",
)
title(548, "Limits and next experiment")
para(
    572,
    "One training seed, one laptop and a single test pass limit generalization. Compare larger crops on grid, screw and capsule, vary the projection seed and profile each backend independently. A production gate needs category-specific costs for false accepts and rejects.",
    9.5,
)
title(660, "References and artifacts")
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
        (
            "Code, per-image scores, timing logs and reproduction scripts",
            "https://github.com/LatkoNazar/edge-anomaly-detection",
        ),
    ]
):
    y = 684 + i * 21
    txt(45, y, name, 9, "R", teal)
    c.linkURL(url, (45, 840 - y, 540, 854 - y))
c.save()
