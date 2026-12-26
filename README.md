**English | [Українська](README.uk.md)**

# Industrial anomaly detection on MVTec AD with PatchCore Dual

Choose a product, then inspect a photo or a webcam stream. PatchCore Dual compares each part with examples of good parts, highlights suspicious regions and returns **Pass** or **Reject**. The same laptop can inspect 15 product categories by switching reference banks.

[Try the web demo](https://latkonazar.github.io/edge-anomaly-detection/) · [Research paper](docs/paper.md) · [All studies](docs/README.md) · [Run locally](#run-locally)

[Watch with controls](https://latkonazar.github.io/edge-anomaly-detection/inspection-line.mp4?v=lab60) · [Download MP4](https://raw.githubusercontent.com/LatkoNazar/edge-anomaly-detection/master/docs/inspection-line.mp4?v=lab60) · 30 seconds · 1600 × 900 · 60 FPS · silent

https://github.com/user-attachments/assets/065e546e-847c-4f72-8c4d-8ae47919c9a1

The conveyor replays [24 recorded decisions](benchmarks/edge/live.csv) from **PatchCore Dual Live**. Each scan shows the score, product threshold and measured GPU time. The animation slows the belt for readability. The final chart compares [two 30-second runs](benchmarks/edge/live_video.csv) on the same virtual 60 FPS source.

On the MVTec AD test set, Dual classified **1,645 of 1,725 images correctly (95.36%)** with up to **14.284 MB per product**. Median inference took **99.27 ms on CPU** and **14.03 ms on GPU in live mode**. A larger DINOv2 hybrid reached 96.99% and needed up to 75.15 MB. [What the size limit costs](docs/paper.md#4-what-the-size-limit-costs)

## Run locally

For a first inspection, open the [station](https://latkonazar.github.io/edge-anomaly-detection/), select **bottle** and click **Run line**. Try **Upload image** or **Start camera** with the part centered against a similar background. **Run all three** runs three smaller detectors on the same frame.

For a local copy with the models and samples included, use Git and Python 3. Open [localhost](http://127.0.0.1:5050/) after starting the server.

```bash
git clone --depth 1 --branch gh-pages https://github.com/LatkoNazar/edge-anomaly-detection.git inspection-site
python3 -m http.server 5050 --bind 127.0.0.1 --directory inspection-site
```

This runs inference inside the browser. For the measured laptop speeds, follow the [native CPU and CUDA setup](quality/dual.md#web-station) in the source checkout. With the trained product files in place, inspect a single image from the repository root.

```bash
.gpu/bin/python -m quality.inspect --category bottle --device cpu --inspect data/mvtec/bottle/test/good/000.png
```

A score above the product threshold gives `reject = 1`. The normal percentile shows where the score falls among good calibration images. A high percentile alone cannot tell you the probability of a defect.

## Evaluation and limitations

We tested 15 known categories, with a separate bank and threshold for each. Defective parts are the positive class. The table pools all 1,725 test images. Timings cover warm model inference at batch size one on a Ryzen 5 6600H and an RTX 3050 Laptop.

| Dual backend | Accuracy | Precision | Recall | F1 | Median | p95 |
|---|---:|---:|---:|---:|---:|---:|
| [CPU · indexed](benchmarks/edge/indexed.csv) | 95.36% | 96.82% | 96.82% | 96.82% | 99.27 ms | 143.53 ms |
| [GPU · Live](benchmarks/edge/live.csv) | 95.36% | 96.67% | 96.98% | 96.83% | 14.03 ms | 25.62 ms |
| [GPU · exhaustive](benchmarks/edge/replay.csv) | 95.36% | 96.67% | 96.98% | 96.83% | 22.63 ms | 26.27 ms |

**The same accuracy hides different errors.** The CPU passed two good carpet samples that the GPU rejected. It also missed glue on a grid and a gray stroke on a tile. In total the CPU missed 40 defects and rejected 40 good parts. [Per-product results and failure cases](docs/paper.md#5-where-dual-fails)

**CPU camera test.** The overview alone can prove a rejection. Every pass still requires both views. At 30 FPS input the CPU returned **15.40 decisions/s** on alternating good and defective bottles and 29.93 on a synthetic pattern that always triggered early rejection. Across [all 1,725 files](benchmarks/edge/cpu_live.csv) it skipped 714 detail passes and preserved every indexed CPU decision. [Timing and reproduction](quality/dual.md#cpu-camera-decisions)

**60 FPS camera test.** On the same virtual 640 × 480 source, local CUDA delivered **58.12 decisions/s** in live mode versus 34.97 with exhaustive search. Live mode displayed 1744 decisions in 30 seconds, with 45.1 ms p95 from frame preparation to decision. Browser-only inference delivered about 0.8 decisions/s in a separate test. Physical capture needs validation. [Frame timings](benchmarks/edge/live_video.csv) · [Setup](quality/dual.md#high-rate-cuda-station)

## How Dual works

A frozen ResNet-18 sees a 256 px overview and a higher-resolution detail view. Each patch votes by its distance to the closest normal example. We smooth the distances and combine the four strongest responses from each view. A product-specific limit turns the joint score into a decision.

The CPU searches six of 512 groups, then checks the most suspicious neighborhoods against the entire bank. On 75 matched inputs this cut median time from 577.72 to 99.61 ms. Convolution weights and reference vectors use INT8 storage. CPU arithmetic is FP32 and GPU arithmetic is FP16. [Index and calibration](quality/dual.md) · [Paired controls](docs/acceptance.md#paired-execution-test)

## Earlier approaches

We compared Student–Teacher, EfficientAD and PatchCore under the same 256 px protocol. PatchCore led with 88.52% accuracy. Adding a detail view helped most on small defects. On screws, accuracy rose from 56.88% with the compact Edge model to 91.88% with Dual. [Model comparison](docs/paper.md#3-which-detector-to-start-with) · [DINOv2 experiments](quality/vit.md) · [Original bottle study](paper/study.md)

<details>
<summary>What if the next part belongs to an unknown category?</summary>

A local defect can leave most patches recognizable. In [15 held-out category trials](paper/consensus.md), the median patch distance separated unfamiliar products from damaged known products with 0.9974 macro AUROC. The operating threshold still flagged 5.10% of known defects as unfamiliar.

[Automatic grouping](paper/stream.md) recovered 15 banks from 2,900 shuffled good images. [Incremental updates](paper/online.md), the [return loop](paper/return-line.md) and [visual review](paper/decisions.md) explore what happens when a new product arrives damaged. The live station keeps the selected bank fixed.

</details>

## GitHub Pages

Edit the [layout](web/index.html), [styles](web/style.css) and [station logic](web/app.js) in `master`. [Dual inference](web/dual.js) uses a [browser worker](web/dual-worker.js). The [build script](web/build.py) assembles the static site from local model artifacts. GitHub serves the root of [`gh-pages`](https://github.com/LatkoNazar/edge-anomaly-detection/tree/gh-pages). Changes to `master` require a separate publish to that branch.

## Experiment setup

We used seed 42, 2,900 normal training images to build the banks and 729 separate normals for calibration. We repeatedly examined the test set during development. Results are exploratory and need an independent production trial.

[Dataset and baseline](PROJECT.md) · [Training](quality/README.md) · [Reproduce Dual](quality/dual.md#reproduce) · [Deployment and edge migration](docs/acceptance.md) · [Glossary](GLOSSARY.md)

## Credits

Nazar Latko developed the model experiments. Ivan Kharkivskyi contributed the original web application and GPU interface. [Project history and source snapshots](docs/history.md)

The source code is [MIT licensed](LICENSE). Samples, overlays and the conveyor replay use [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) by MVTec Software GmbH via [Voxel51](https://huggingface.co/datasets/Voxel51/mvtec-ad) under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Respect the noncommercial terms. Third-party weights and runtimes retain their own licenses.
