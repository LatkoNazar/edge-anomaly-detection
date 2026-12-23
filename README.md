# Edge anomaly detection

[**Open the inspection station**](https://latkonazar.github.io/edge-anomaly-detection/) · [Paper (PDF)](paper/quality.pdf) · [Conveyor video](docs/inspection-line.mp4) · [Українською](README.uk.md)

**[Production pilot](docs/acceptance.md#production-selection)** — PatchCore Dual uses one frozen bundle per known product. The same 1,725 images yielded **95.36% accuracy** on both devices. Median model latency was **99.27 ms on CPU** (max 178.65 ms) and **22.63 ms on GPU** (max 28.74 ms). On 75 matched frames, indexed CPU search was 5.80× faster than exhaustive FP32 and CUDA FP16 was 2.04× faster than CUDA FP32. [CPU replay](benchmarks/edge/indexed.csv) · [Local webcam setup](quality/dual.md#web-station). Browser-only inference is slower. Physical line validation remains open.

**[DINOv2 + PatchCore](quality/vit.md)** reached **96.99%** pooled accuracy across 15 known products (1,673/1,725). The hybrid missed 17 defects and rejected 35 normal parts. DINOv2 alone reached 95.83%. The hybrid needs up to 75.15 MB per product. These exploratory CUDA results are separate from the browser demo. [All 17 profiles](benchmarks/vit/results.csv) · [Paired errors](benchmarks/vit/paired.csv)

**[Two-scale PatchCore](quality/dual.md)** achieved **95.36%** binary accuracy (1,645/1,725) across 15 known categories. On GPU it missed 38 defects and rejected 42 normal items. The largest bundle is **14.284 MB** per product. Convolution weights and banks use INT8 storage with local CUDA FP16 execution. This exploratory result reflects repeated test-set analysis and needs independent validation. [PNG replay](benchmarks/edge/replay.csv).

**PatchCore Edge 256** inspects a known product. Across 1,725 images from 15 categories, INT8 reached **88.00% accuracy**, **7.61 ms** median CPU inference on Ryzen 5 6600H and **3.14 MB** per product graph. With four threads it was 1.30× faster and 4.05× smaller than FP32.

[Requirements, 60-second demo and Docker](docs/acceptance.md) · [CPU benchmark](benchmarks/edge/runs.csv) · [Per-frame decisions](benchmarks/edge/decisions.csv)

**Limits.** Severe damage can make known products look unfamiliar. Select the product by operator or line recipe and hold uncertain parts for review. A separate fault suggestion scored just 31.21% on 1,163 defects across four families. It needs labeled real examples and has no effect on sorting.

### Model comparison

The 560 px DINOv2 retrieval reference correctly classified 1,641 of 1,725 test images. In the browser, choose a product and click **Run all three** to compare the compact models and their heatmaps on one frame.

| Model | Image AUROC | Pooled accuracy | GPU median |
|---|---:|---:|---:|
| Student–Teacher 256 | 0.868 | 68.93% | 2.04 ms |
| EfficientAD 256 | 0.871 | 72.17% | 2.69 ms |
| PatchCore 256 | 0.960 | 88.52% | 1.89 ms |
| DINOv2 448 | 0.988 | 94.26% | 17.66 ms |
| DINOv2 560 | 0.990 | 95.13% | 31.09 ms |
| PatchCore 256 + detail | 0.981 | 95.36% | 22.63 ms |
| DINOv2 detail | 0.989 | 95.83% | — |
| DINOv2 + PatchCore | 0.990 | **96.99%** | 72.39 ms |

[Full benchmark](benchmarks/quality/overall.csv) · [GPU quick start and protocol](quality/README.md) · [Earlier report](paper/inspection.pdf)

DINOv2 exceeds the 15 MB budget and runs separately on CUDA. It missed 39 defects, including 23 screws. Physical camera validation remains open. The conveyor and measurements below describe the original 96 px fast profile.

[![Conveyor replay with bottle inspection, pass and reject lanes](docs/line.jpg)](docs/inspection-line.mp4)

### Try it in a browser

Select a category and choose **INT8** or **FP32**. Click a sample, run a 12-item sequence, open your own photo or enable a webcam. Center the part and match the sample lighting. Each frame stays on your device. The orange box marks high-scoring patches. The label is the dataset reference, independent of the model decision.

The [30-second video](docs/inspection-line.mp4) replays actual native INT8 decisions for bottles, metal nuts and hazelnuts. Belt speed is illustrative. The live app runs fresh PatchCore inference in WebAssembly with a bank calibrated for that runtime.

### Earlier 96 px results

| Native model | Image AUROC | Pixel AUROC | F1 | CPU median |
|---|---:|---:|---:|---:|
| Student–Teacher FP32 | 0.827 | 0.864 | 0.655 | 29.19 ms |
| EfficientAD variant FP32 | 0.786 | 0.848 | 0.594 | 30.63 ms |
| PatchCore FP32 | **0.855** | **0.913** | 0.751 | 5.59 ms |
| PatchCore INT8, original bank | 0.836 | 0.846 | 0.665 | **5.23 ms** |
| PatchCore INT8, rebuilt bank | 0.834 | 0.901 | **0.756** | 5.26 ms |

Metrics average categories equally. Latency pools 1,725 images per model on a Ryzen 5 6600H. [All precisions](benchmarks/overall.csv) · [Per-category errors](benchmarks/categories.csv) · [GPU timings](benchmarks/gpu.csv) · [Browser measurements](benchmarks/browser.json)

**Limits.** Rebuilt INT8 reached 71.5% pooled binary accuracy. It missed 109 defective screws and one defective bottle. The 95% accuracy and 2× speedup targets remain unmet. The model requires a known product category and does not name the defect. A synthetic 30 FPS source verified the webcam path. Physical cameras, embedded boards and factory lighting remain untested.

### Reproduce

Follow the [Edge protocol](quality/README.md) for 256 px models or the [pilot protocol](PROJECT.md) for 96 px. For a quick local copy of the published demo, use Git and Python 3 without training.

```bash
git clone --depth 1 --branch gh-pages https://github.com/LatkoNazar/edge-anomaly-detection.git inspection-site
python3 -m http.server 5050 --bind 127.0.0.1 --directory inspection-site
```

Open [localhost:5050](http://127.0.0.1:5050). [Glossary](GLOSSARY.md) · [Migration map](docs/history.md) · [Original bottle pilot](paper/study.md)

### Credits

Original project code uses the [MIT license](LICENSE). Resized samples, overlays and the conveyor replay use [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) from MVTec Software GmbH via the [Voxel51 mirror](https://huggingface.co/datasets/Voxel51/mvtec-ad) under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Respect the noncommercial dataset terms. Third-party weights, runtime libraries and earlier contributions retain their own terms.

<details>
<summary>Exploratory mixed-product studies</summary>

[Gemini Decision 2 pilot](paper/decisions.md) · The reviewer flagged all 44 known defects routed to novelty review and falsely flagged 6 of 30 good comparisons. No bank was activated.

[Product change and return loop](paper/return-line.md) · A replay of 1,800 scenarios tests the buffer when a new product arrives damaged.

[Severe damage audit](paper/online.md#severe-damage-versus-novelty) · An experimental second check recovered 22 of 44 known defects labeled unfamiliar, at the cost of 10 missed novelty alerts.

[Incremental DINOv2 error audit](paper/online.md) · Learning groups one reference at a time yielded 15 banks. The full system corrected 184 prior errors and introduced 74 on the same 1,725 frames.

[Automatic bank discovery](paper/stream.md) recovered 15 product groups from 2,900 shuffled normal images. Three-way inspection correctly handled 1,474 of 1,725 all-known test frames.

[Open-set study on 15 held-out products](paper/consensus.md) · Median patch distance gave 0.9974 AUROC for unfamiliar products versus known defects. The proxy threshold flagged 5.10% of known defects as unfamiliar.

</details>
