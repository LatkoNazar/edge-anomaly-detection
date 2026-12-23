# Inspection station • acceptance and migration

[Station](https://latkonazar.github.io/edge-anomaly-detection/) · [Paper](../paper/quality.pdf) · [Raw CPU results](../benchmarks/edge/runs.csv) · [Training](../quality/README.md)

Use [PatchCore Dual](../quality/dual.md#web-station) for a known product. One frozen ResNet-18 embeds two views. Each bank supplies patch distances, each view contributes its four strongest weighted responses and the calibrated joint score determines rejection. The browser uses WebAssembly. For laptop timings select the local native backend. The separate Edge 256 experiment includes an optional fault classifier.

## Production selection

**Pilot two-scale PatchCore on an NVIDIA laptop with a fixed product recipe.** Keep the current inspection process in control during validation. Dual clears the pooled quality, warm model latency, per-product size and paired speed targets. Camera throughput varies with load. Physical acceptance is pending. The 15 MB target is specific to this project and counts one product at a time. Size on disk does not predict runtime RAM or total fleet storage.

| Setting | Recommendation | Evidence and constraint |
|---|---|---|
| GPU and 15 MB cap | Two-scale PatchCore | 95.36% pooled accuracy, 14.284 MB including calibration, 14.03 ms median live GPU on 1,725 frames. Weights and banks are stored in INT8 and run in FP16. CPU uses the same trained bundle. |
| CPU fallback | [Dual with early rejection](../quality/dual.md#cpu-camera-decisions) | 95.36% pooled accuracy, 87.76 ms median, 172.40 ms maximum. At 30 FPS input the mixed bottle replay yielded 15.40 decisions/s. |
| Lower compute budget | Edge 256 for a supervised trial on selected products | 3.14 MB graph, 7.61 ms median CPU. Pooled accuracy is 88%. Check local performance before accepting any item automatically. |
| More storage and higher cost of missed defects | Four-view DINOv2 + PatchCore as a research reference | 96.99%, 17 misses versus 38 on two-scale PatchCore. Up to 75.15 MB and 124.54 ms median PNG-to-decision time. |
| Standalone transformer | DINOv2 detail for comparison | 95.83%, up to 60.87 MB as packaged. The encoder alone is 22.91 MB. |

### Paired execution test

[Raw timings and decisions](../benchmarks/edge/production.csv) cover the same five evenly spaced files from each product. Seed 42 during bank creation, batch one, the [two-scale framing and preprocessing](../quality/dual.md), PyTorch 2.6.0 CUDA 12.4. The GPU runs used two host threads, five warm-ups each, TF32 disabled and alternating precision order. CPU used six threads and two warm-ups. Model timing includes transfers, excludes decoding, resizing and the final decision. File timing also includes those steps.

| Execution of the same 14.284 MB bundle | Median ms | p95 ms | Maximum ms |
|---|---:|---:|---:|
| RTX 3050 Laptop FP32 | 44.80 | 46.09 | 47.12 |
| RTX 3050 Laptop FP16 | 21.93 | 23.55 | 23.74 |
| Ryzen 5 6600H FP32 full search | 577.72 | 649.23 | 679.36 |
| Ryzen 5 6600H FP32 indexed | 99.61 | 135.66 | 144.12 |

The indexed row uses the 75 matching IDs from a [separate 1,725-frame replay](../benchmarks/edge/indexed.csv) after five warm-ups per product. The ratio of CPU medians was **5.80×**. All 75 indexed decisions agreed with full search. Over the complete test, four decisions changed. The CPU missed two additional defects and recovered two normal products.

The ratio of GPU medians was **2.043×**. All four modes agreed on 75 decisions. Five product-level ratios were below 2×. The FP32 control expands the same quantized parameters, so this measures a change in arithmetic precision. A speedup attributable to INT8 kernels or relative to an independently fitted uncompressed model has not been established.

### CPU fallback and release criteria

On the [native Edge 256 test](../benchmarks/edge/decisions.csv), bottles (82/83), cables (146/150) and tiles (114/117) each exceeded 95% on accuracy, precision, recall and F1. These are exploratory candidates for physical CPU trials. Only 53 of 119 defective screws were detected. Do not silently switch models on GPU loss. Hold affected items for review until a separately calibrated fallback has passed the product-specific trial.

Before automatic sorting, freeze the product recipe and test independent camera captures. Track escapes and false rejects by defect type, latency from trigger to diverter, frame drops and switching to CPU under load. The GPU demo processes live video. No physical 30 FPS line was tested.

## Evidence against the GlobalLogic brief

| Requirement | Finding |
|---|---|
| Above 95% binary accuracy | Dual CPU scored **95.36%**, precision, recall and F1 each **96.82%**. Edge 256 scored **88.00%** on 1,725 images across 15 products. Precision 93.97%, recall 89.27%, F1 91.56%. 135 defects passed and 72 good parts failed. The [two-scale CUDA detector](../quality/dual.md) achieved **95.36%** with 14.284 MB per product, precision 96.67%, recall 96.98% and F1 96.83%. Its INT8 weights expand to FP16 for inference. The separate DINOv2 560 reference reached 95.13% and exceeds the size budget. |
| Classify defects | [Four-family pilot](../benchmarks/edge/family_metrics.csv) scored 31.21% on 1,163 mapped defects. With 467 good items and the binary gate, 43.31% were correct. 95 defects were unmapped (55 combined, 30 generic defective, 10 poke_insulation). Collect independent real examples by fault type before relying on these labels. |
| Under 15 MB and 4× smaller | Dual takes up to 14.284 MB including calibration. A 4× compression ratio for Dual is unverified. Edge 256 largest per-product graph 12.708 → 3.135 MB (4.05×). Excludes runtime, calibration, optional 102 KB family head and other products. Static INT8 convolutions, bank pruned from 1,024 to 704 vectors, stored INT8 and matched after dequantization. No convolution channels removed. ONNX Runtime graph optimization enabled. |
| Over 2× faster within 2 percentage points | For two-scale CUDA, see the paired test above. Edge 256 falls short. Ryzen 5 6600H, 4 threads, 256 px, FP32 9.89 ms → Edge 7.61 ms (1.30×), loss 0.52 pp. Single-thread FP32 was 37 ms. [192 px](../benchmarks/edge/small.csv) reached 4.22 ms and 84.70%, losing 3.83 pp against 256 FP32. |
| CPU below 200 ms and GPU below 100 ms | Live CPU p95/max 110.00/172.40 ms. GPU live 25.62/35.91 ms, exhaustive 26.27/28.74 ms. Edge CPU p95 8.40 ms, max 12.47 ms. PatchCore FP32 256 on RTX 3050 Laptop p50 1.89 ms. [GPU data](../benchmarks/quality/overall.csv). Model timings exclude camera, browser and actuator. |
| Lighting | For Edge 256, multiplying RGB by 0.8 or 1.2 with clipping and frozen thresholds gave 85.51% or 90.49%. False rejects rose to 126 or 137. Real capture still needs validation. |
| Live 30 FPS | On the [60 FPS virtual input](../benchmarks/edge/live_video.csv), live CUDA delivered 58.12 updates/s versus 34.97 for full search. Earlier [Dual video logs](../benchmarks/edge/dual_video.csv) show 899 updates over 30 seconds on local CUDA and 742 with a concurrent WASM replay. Earlier 5 s tests gave 26.4–30 updates/s on GPU, 6.2–7 on CPU and about 0.8 in single-thread WASM. Chromium, virtual 640 × 480, 30 FPS input, bottle, 3 s per mode during recording. Approximate processed FPS was 30 for 96 px WASM, 10 for Edge 256 WASM, 16 for local CPU and 16 for local CUDA at 256 px. Short smoke tests only. Busy frames are skipped. |
| Live tools | Heatmaps on the active frame and comparisons, normal percentile at 256 px, optional family softmax, latency, processed FPS, precision switch, PNG and silent video. Scores are uncalibrated for defect probability. Heatmaps show patch distances. Grad-CAM is absent. CPU and NVIDIA utilization require localhost. |

Measurements use seed 42, batch one, five CPU warm-ups and held-out normal calibration. See the [per-image decisions](../benchmarks/edge/decisions.csv). All 180 Edge browser sample decisions matched native CPU in one replay. This tests implementation agreement only.

## 60-second presentation

Before the demo, grant camera access on localhost, warm each model and select bottle. Generate the [cards](../paper/cards.py) with `python -m paper.cards artifacts/cards.pdf` after preparing the dataset, demo assets and ReportLab. Print them at actual size on matte paper and put the IDs on the back after trimming. Set up a white backdrop and a diffuse desk lamp. Fix the camera 20–30 cm above the card, center the square crop and lock focus and exposure. Keep IDs outside the crop.

| Time | Action |
|---|---|
| 0–10 s | Select Dual GPU INT8, start camera and recording. Show the FPS counter and a clean bottle. |
| 10–25 s | Swap cards every 3–4 s. Show a large break, contamination and a good bottle. Compare the heatmap and verdict with the key. |
| 25–40 s | Stop recording. Keep Dual and select a saved sample. Compare FP32 and INT8 on that frame. Explain any differing decisions. |
| 40–50 s | Click Run all three for the three smaller detectors and their heatmaps. Mention small defects that can be missed. |
| 50–60 s | Switch to Dual CPU on the laptop, show utilization and kernel timing. Save a frame. Explain the accuracy and speed trade-off. |

Score all 12 printed cards before presenting. Record misses, false rejects, frame drops and swap time separately. A print test cannot establish factory accuracy.

## Local laptop and Linux container

From a clean checkout of master, prepare the published models once. Keep the model directory separate from the source tree when serving untrusted clients. This server is for local demonstration only.

```bash
mkdir -p artifacts/site
git clone --depth 1 --branch gh-pages https://github.com/LatkoNazar/edge-anomaly-detection.git artifacts/published
git -C artifacts/published archive HEAD | tar -x -C artifacts/site
python3.12 -m venv .station
.station/bin/python -m pip install -r requirements-demo.txt
STATION_THREADS=4 .station/bin/python -m demo.app
```

Open [localhost](http://127.0.0.1:5050/). The public site processes images in the browser. The Local option sends normalized frames to the loopback server. For CUDA FP32 first build the training artifacts in the [GPU protocol](../quality/README.md), then launch with `STATION_CUDA=1 .gpu/bin/python -m demo.app`. For native Dual, use [these launch instructions](../quality/dual.md#web-station) after preparing artifacts/site. The precision comparison follows the selected Dual backend. The 256 px multi-model comparison always uses browser graphs.

For CPU Docker, use the same prepared artifacts/site directory. The image includes browser assets and all product graphs. It does not require a camera device mount.

```bash
docker build -t inspection-local .
docker run --rm -p 127.0.0.1:5050:5050 inspection-local
```

## Migration plan

| Target | Initial configuration | Measurement |
|---|---|---|
| Laptop | Dual CPU FP32 with six threads or CUDA FP16. Edge CPU uses ONNX Runtime with four threads. | Measured above |
| Raspberry Pi | 64-bit Linux, compatible ARM64 ONNX Runtime, start with two threads and one product | Pending hardware |
| Jetson | Match runtime to JetPack, test CPU first, then validate TensorRT layer support and precision | Pending hardware |

1. For Dual, transfer detail.pt, context.pt and relative.npz together. For Edge 256 transfer one product graph, edge.bin and its manifest threshold. Verify runtime availability and graph I/O. Run reference images through the same Python CPU path before enabling accelerators. Configure STATION_SITE and STATION_THREADS per device. The CUDA switch requires PyTorch and original weights.
2. Replace browser capture with the industrial camera SDK. Associate each trigger, serial number and encoder position with one frame. Convert BGR or Bayer to RGB, crop to the reference viewpoint, prepare both [Dual views](../quality/dual.md#method) or a single 256 square for Edge and use [the same normalization](../quality/models.py).
3. Compare distances and decisions against native reference outputs. Rebuild calibration on verified normals from the target camera. Reserve separate real defects and normal parts for final testing.
4. Sweep thread count and log sustained throughput, p95 trigger-to-output time, memory, temperature and dropped frames. For each skipped or missing trigger, hold that part for review. Check that latency plus actuator delay fits the distance to the sorter divided by belt speed.
5. Validate in shadow mode with the diverter disabled. Version thresholds and banks together. Restore the previous validated version if false releases increase.

## Local CUDA accuracy profile

The [two-scale replay](../benchmarks/edge/replay.csv) on RTX 3050 Laptop used five warm-ups per category. CUDA p50/p95/max was 22.63/26.27/28.74 ms. From PNG file to decision the corresponding values were 62.01/72.17/101.63 ms. One of 1,725 files exceeded 100 ms. Camera, display and actuation remain unmeasured. Keep an Inspector instance loaded. A single cold first prediction in a fresh process took 369 ms excluding model construction. Set STATION_EXHAUSTIVE=1 to replay that GPU configuration. The default GPU selector uses [indexed live CUDA](../quality/dual.md#high-rate-cuda-station). Display times include additional browser work. The native CPU selector uses the indexed fallback.

## Higher-accuracy research comparison

The [DINOv2 follow-up](../quality/vit.md) achieved 95.83% with DINOv2 alone and 96.99% with four-view DINOv2 and PatchCore fusion. The hybrid takes up to 75.15 MB per product and is outside the 15 MB target. It is available in the local CUDA research CLI. The deployed browser app and the under-budget model retain their separate measurements.
