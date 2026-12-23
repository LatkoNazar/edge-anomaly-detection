# Two-scale visual inspection under a 15 MB model budget

Nazar Latko · Technical report · MVTec AD, 15 product categories

[Repository](../README.md) · [Research index](README.md) · [Interactive inspection](https://latkonazar.github.io/edge-anomaly-detection/) · [Measurements](../benchmarks/edge/)

## Abstract

We evaluated binary inspection of a known product under a 15 MB storage limit. On 1,725 MVTec AD test images, a two-scale PatchCore detector classified 1,645 correctly (95.36%). The GPU configuration missed 38 of 1,258 defects and rejected 42 of 467 good parts. An indexed CPU implementation reached the same accuracy with four different decisions. The largest single-product bundle occupied 14.284 MB. A DINOv2 hybrid made 28 fewer errors but required up to 75.15 MB.

We used the test set repeatedly to choose model variants. The results describe this benchmark. Estimating performance on a production line requires independent camera captures and a product-specific decision threshold.

[Methods](#2-training-and-calibration) · [Detector comparison](#3-which-detector-to-start-with) · [Failure analysis](#5-where-dual-fails) · [Latency](#6-from-model-time-to-webcam-throughput) · [Reproduction](#7-reproduction-and-remaining-work)

## 1. Task and measurement

An operator selects the product. Given one RGB image, the detector either accepts the part or flags it for inspection. A strongly damaged screw still belongs to the screw category. Choosing the correct product automatically is a separate [open-set experiment](../paper/consensus.md).

We evaluated the following engineering targets. Pooled accuracy, precision, recall and F1 should exceed 95%. Warm model inference should take less than 100 ms on GPU or 200 ms on CPU. A single active product should fit below 15 million bytes on disk. The storage budget includes the encoder, both banks and calibration. All 15 products together require more space. The runtime also allocates expanded weights and temporary buffers.

A defect is the positive class. A miss lets a defective part through. A false reject sends a good part to inspection. We count each test image once for accuracy, precision, recall and F1. For image AUROC we calculate each category separately and average the 15 values. AUROC measures ranking over thresholds. Only the frozen threshold determines which way a part goes.

## 2. Training and calibration

We split the 3,629 normal training images of [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) within each category. Every fifth file in sorted order, starting at zero, went to calibration. This left 2,900 images for training or reference selection and 729 for calibration. The test set contained 1,258 defective and 467 good images. We used seed 42, RGB bilinear resizing and ImageNet normalization.

For Dual we scored each calibration image using spatial weights and background statistics fitted on the other calibration images of that product. We took the 95th percentile of these scores, then refitted the statistics on all calibration normals. We froze each threshold before replay. The nominal percentile controls the calibration operating point. It offers no guarantee of 95% test accuracy.

We used test errors to guide subsequent choices of framing, normalization and model family. Test labels stayed out of bank fitting and threshold estimation. The final comparison is exploratory because we repeatedly inspected the same test set.

### Decision rule

Let $u$ and $v$ denote the calibrated detail and overview scores. For category $c$, let $C_c$ be the normal calibration set. The superscript $(-i)$ indicates that image $i$ was excluded when estimating the spatial weights and background statistics used to score it.

$$
s(x) = \sqrt{u(x)^2+v(x)^2}, \qquad
\tau_c = Q_{0.95}\left(\{s^{(-i)}(x_i): i \in C_c\}\right)
$$

We reject an item when $s(x) > \tau_c$. A score exactly at the threshold passes. The heatmap in the [demo](https://latkonazar.github.io/edge-anomaly-detection/) shows the spatial distribution of patch responses. Its colors do not estimate the probability of a defect.

## 3. Which detector to start with

All three 256 px variants share an ImageNet-pretrained ResNet-18 teacher. We pool features from stages two and three on a 32 × 32 grid. Student–Teacher predicts the teacher’s 384 feature channels from RGB. Our EfficientAD adaptation adds reconstruction and a second prediction head. We trained each student for 320 AdamW steps with batches of eight. PatchCore instead selects 1,024 representative normal descriptors per product and measures the distance from a query patch to its nearest reference.

| Detector, 256 × 256 | Macro AUROC | Accuracy | Misses | False rejects | GPU median |
|---|---:|---:|---:|---:|---:|
| Student–Teacher | 0.868 | 68.93% | 470 | 66 | 2.04 ms |
| EfficientAD adaptation | 0.871 | 72.17% | 390 | 90 | 2.69 ms |
| PatchCore | 0.960 | 88.52% | 135 | 63 | 1.89 ms |

[Full tables for CPU, GPU and browser](../paper/quality.md) · [CUDA results](../benchmarks/quality/overall.csv) · [Training protocol](../quality/README.md) · [Implementations](../quality/models.py)

PatchCore made 255 fewer misses than the EfficientAD adaptation and rejected 27 fewer good parts. It also left room in the latency budget for a second view. These results apply to the implementations and training budget above.

## 4. What the size limit costs

Dual keeps the 256 px overview and adds a detailed 640 × 640 view. Screws are aligned by their silhouette and cropped to 960 × 320. Capsules use a central 800 × 480 crop. A second bank holds up to 28,672 detail descriptors. Both views share the same frozen encoder.

For each scale, we smooth patch distances over 3 × 3 neighborhoods, downweight positions that often score high on good parts and average the four strongest remaining responses. We exclude a border of three detail cells and one overview cell, then normalize each view by its median score on calibration normals. For textures we also correct for shifts in the median patch distance across the whole image. The final score is the Euclidean norm of the two scale scores. A score strictly above the category threshold triggers rejection. [Scoring code](../quality/dual.py)

| Configuration | Correct | Accuracy | Misses | False rejects | Largest bundle |
|---|---:|---:|---:|---:|---:|
| Edge 256 INT8 | 1,518 | 88.00% | 135 | 72 | 3.14 MB¹ |
| PatchCore Dual, CUDA | 1,645 | 95.36% | 38 | 42 | 14.284 MB |
| DINOv2 detail | 1,653 | 95.83% | 31 | 41 | 60.87 MB |
| DINOv2 + PatchCore | 1,673 | 96.99% | 17 | 35 | 75.15 MB |

¹ Edge counts its ONNX graph only. Other rows include the active product’s calibration and reference data. [Edge decisions](../benchmarks/edge/decisions.csv) · [Dual results](../benchmarks/edge/relative.csv) · [17 DINOv2 configurations](../benchmarks/vit/results.csv)

The standalone DINOv2 detail model reduced misses by seven and false rejects by one compared with CUDA Dual. The four-view geometric mean reduced both error types relative to CUDA Dual, with 21 fewer misses and seven fewer false rejects. This distinction matters when the cost of shipping a defect exceeds the cost of a second inspection.

## 5. Where Dual fails

### Binary classification

| Backend | True positives | True negatives | False positives | False negatives | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| GPU live | 1,220 | 425 | 42 | 38 | 96.67% | 96.98% | 96.83% |
| CPU indexed | 1,218 | 427 | 40 | 40 | 96.82% | 96.82% | 96.82% |

On GPU, **3.02% of defective parts passed** and **8.99% of good parts were rejected**. The corresponding CPU rates were 3.18% and 8.57%. The denominators differ because 72.93% of test images contain a defect. A factory with fewer defects may see a much smaller fraction of genuine faults among its rejected items.

### Product breakdown

The per-product counts below use the same images and thresholds on both devices. The last two columns show the CPU errors.

| Product | Images | GPU correct | CPU correct | Misses | False rejects |
|---|---:|---:|---:|---:|---:|
| Bottle | 83 | 83 | 83 | 0 | 0 |
| Cable | 150 | 141 | 141 | 4 | 5 |
| Capsule | 132 | 119 | 119 | 12 | 1 |
| Carpet | 117 | 105 | 107 | 0 | 10 |
| Grid | 78 | 77 | 76 | 1 | 1 |
| Hazelnut | 110 | 110 | 110 | 0 | 0 |
| Leather | 124 | 122 | 122 | 0 | 2 |
| Metal nut | 115 | 113 | 113 | 0 | 2 |
| Pill | 167 | 159 | 159 | 7 | 1 |
| Screw | 160 | 147 | 147 | 9 | 4 |
| Tile | 117 | 116 | 115 | 1 | 1 |
| Toothbrush | 42 | 39 | 39 | 0 | 3 |
| Transistor | 100 | 97 | 97 | 2 | 1 |
| Wood | 79 | 74 | 74 | 2 | 3 |
| Zipper | 151 | 143 | 143 | 2 | 6 |
| **Total** | **1,725** | **1,645** | **1,645** | **40** | **40** |

Capsules accounted for 12 of the 40 CPU misses. On carpet, every CPU error was a false reject. Tightening a single threshold for all products would put those two categories in conflict.

Only four decisions differed. The GPU rejected all four, while the CPU accepted all four. Scores below are rounded after the decision.

| Test file | Threshold | GPU score | CPU score | CPU outcome |
|---|---:|---:|---:|---|
| grid/test/glue/008.png | 1.8580 | 1.8612 | 1.8542 | Missed glue |
| tile/test/gray_stroke/012.png | 1.5708 | 1.5764 | 1.5534 | Missed stroke |
| carpet/test/good/008.png | 1.5301 | 1.5450 | 1.5185 | Correct pass |
| carpet/test/good/010.png | 1.5301 | 1.5474 | 1.5065 | Correct pass |

[GPU replay](../benchmarks/edge/replay.csv) · [CPU replay](../benchmarks/edge/indexed.csv)

These scores lie close to the threshold. The backends differ in search and arithmetic precision, so the comparison cannot isolate the cause of each change. Before deployment, collect independent examples near each operating point and measure the impact of routing borderline parts to review.

## 6. From model time to webcam throughput

We used a Ryzen 5 6600H, an RTX 3050 Laptop with 4 GB, Python 3.12 and PyTorch 2.6.0 with CUDA 12.4. Dual stores convolution weights and reference vectors in INT8. The CPU expands them to FP32 and the GPU uses FP16. Warm batch-one model timings include transfers and exclude file decoding, resizing, final scoring, display and actuation.

The CPU builds 512 balanced groups in memory and searches six groups for each detail patch. It rescans the neighborhoods of the eight strongest candidate positions against the full bank. The context search stays exhaustive. The CPU implementation also folds batch normalization into convolutions and uses channels-last tensors.

| Device and path | Median | p95 | Maximum |
|---|---:|---:|---:|
| CPU indexed, 1,725 images | 99.27 ms | 143.53 ms | 178.65 ms |
| GPU live, 1,725 images | 14.03 ms | 25.62 ms | 35.91 ms |
| GPU exhaustive, 1,725 images | 22.63 ms | 26.27 ms | 28.74 ms |

On 75 matching file IDs, the CPU median fell from 577.72 to 99.61 ms (5.80×). CUDA FP32 to FP16 reduced the median from 44.80 to 21.93 ms (2.04×). Both precision controls used the same stored parameters. These comparisons measure changes to execution, with no isolated estimate of an INT8 kernel speedup. Including PNG input and scoring pushed 41 CPU cases to at least 200 ms. [Paired measurements](acceptance.md#paired-execution-test)

The web station sends the two RGB views to a local backend or runs the detector in a browser worker. We verified 12 published samples per category on each of three backends. All [540 decisions](../benchmarks/edge/dual_web.csv) matched their corresponding native reference. This checks implementation agreement on selected samples.

In a follow-up, the [live GPU path](../quality/dual.md#high-rate-cuda-station) searched 12 of 512 groups and refined 32 neighborhoods. We introduced an exhaustive rescan within 5% of the threshold after observing a missed gray stroke. This triggered on 93 images. The final [live replay](../benchmarks/edge/live.csv) agreed with all 1,725 exhaustive decisions. The reported live times include GPU normalization and the check for rescanning.

At a fixed virtual 60 FPS input (640 × 480, bottle bank), the live path delivered 58.12 updates/s against 34.97 for exhaustive search. The p95 time from frame preparation to decision was 45.1 ms in live mode. The synthetic stream measures cadence and excludes physical camera exposure. Borderline parts can reduce throughput. [Both 30-second trials](../benchmarks/edge/live_video.csv)

In an earlier Chromium trial, the local GPU processed a virtual 640 × 480 bottle stream at 29.97 updates/s for 30 seconds. The p95 elapsed time from input preparation through the decision was 58.9 ms. Up to three frames can be in flight. During concurrent browser inference, throughput fell to 24.73 updates/s and p95 rose to 119.7 ms. [Frame log](../benchmarks/edge/dual_video.csv)

### CPU camera follow-up

Because the joint score is a Euclidean norm, the overview score is a lower bound. If it already exceeds the threshold, the system can reject the frame before encoding the detail view. A pass always uses both views. The [CPU live replay](../benchmarks/edge/cpu_live.csv) skipped 714 detail views and preserved all 1,725 decisions of the indexed CPU version. Mean time dropped from 103.78 to 62.36 ms. Serial throughput estimated from total model time was 16.04 images/s.

A 30 Hz synthetic test pattern yielded 29.93 decisions/s, but every frame was an early rejection. A second 30 Hz stream alternating good and defective bottle images yielded **15.40 decisions/s**. The latter missed the 25–30 FPS goal. Processing a correct part still requires the full detail encoder. Frame sampling depends on load, so this test measures throughput only. [Frame log](../benchmarks/edge/cpu_video.csv) · [Reproduction](../quality/dual.md#cpu-camera-decisions)

## 7. Reproduction and remaining work

To check the reported decisions without downloading images, run this command from the repository root with Python 3.12.

```bash
python3 paper/verify.py
```

The [audit script](../paper/verify.py) joins four execution logs by product and file path, checks each decision against its recorded threshold and recalculates pooled metrics and median model time. It uses the labels in [relative.csv](../benchmarks/edge/relative.csv). It does not run inference.

To repeat the full experiment, start with the [dataset and baseline](../PROJECT.md), then run the [256 px training protocol](../quality/README.md#full-reproduction). Rebuild [Dual](../quality/dual.md#reproduce) and the optional [DINOv2 comparison](../quality/vit.md#reproduction). The [deployment guide](acceptance.md) describes the webcam test and hardware migration.

For a known product under the storage limit, we would pilot Dual with GPU inference and the indexed CPU fallback. Keep physical sorting disabled until a separate run measures missed defects, false rejects, dropped triggers and trigger-to-diverter latency under actual lighting. On mixed lines, severe damage can resemble [a new product](../paper/online.md). Updating a bank from unverified items risks learning a recurring defect as normal.

## References

1. Bergmann et al. [MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection](https://www.mvtec.com/research-teaching/datasets/mvtec-ad). CVPR, 2019. [Dataset attribution](../README.md#credits).
2. Bergmann et al. [Uninformed Students: Student-Teacher Anomaly Detection with Discriminative Latent Embeddings](https://arxiv.org/abs/1911.02357). CVPR, 2020.
3. Batzner et al. [EfficientAD: Accurate Visual Anomaly Detection at Millisecond-Level Latencies](https://arxiv.org/abs/2303.14535). WACV, 2024.
4. Roth et al. [Towards Total Recall in Industrial Anomaly Detection](https://arxiv.org/abs/2106.08265). CVPR, 2022.
5. Oquab et al. [DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193). 2023.

[Research index](README.md) · [96 px baseline and localization examples](../paper/inspection.md) · [Detector comparison](../paper/quality.md)
