# Two-scale PatchCore • Dual for CPU, CUDA and browser

Use this detector for **binary inspection with a known product**. The GPU reference, the browser Edge 256 graph and the optional synthetic defect classifier are independent experiments. An image of an unknown product is outside this model's scope.

## Inspect a file

Use the Python 3.12 CUDA environment from [the GPU setup](README.md). Install the repository requirements in that environment. Extract the supplied weights archive in the project root or follow the reproduction steps below. Each product directory under artifacts/quality contains detail.pt, context.pt and relative.npz. Load trusted weights only.

```bash
.gpu/bin/python -m quality.inspect --category bottle --inspect /path/to/bottle.png
.gpu/bin/python -m quality.inspect --device cpu --category bottle --inspect /path/to/bottle.png
.gpu/bin/python -m quality.inspect --replay artifacts/replay.csv
```

The replay needs the [MVTec AD dataset](../PROJECT.md). A single image needs only its product's three files. Pass an alternative directory containing product folders with `--root`. Use a square RGB crop matching the dataset orientation, framing and lighting. The JSON decision is 1 for reject when score exceeds threshold. Model timing includes host-device transfers. File time includes one image decode, resizing, model time, scoring and the decision, excluding model initialization and actuation.

## Reproduce

Run the [256 px training protocol](README.md) through quality.train to create split.json, rgb.npy, artifacts/resnet.pth and patchcore.pt for all 15 products. No transformer is needed. From the repository root run the following commands.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.gpu/bin/python -m quality.detail
.gpu/bin/python -m quality.context
.gpu/bin/python -m quality.dual
.gpu/bin/python -m quality.inspect --replay benchmarks/edge/replay.csv
.gpu/bin/python -m quality.index_eval
.gpu/bin/python -m quality.production
.venv/bin/python -m pytest -q
```

The published training and replay used an RTX 3050 Laptop 4 GB, PyTorch 2.6.0 CUDA 12.4 and seed 42. Calibration ran on CPU. The GPU uses FP16 arithmetic with INT8 storage of convolution weights and both banks. The largest single-product bundle is 14.284 MB on disk. Runtime memory includes expanded weights, buffers and activations. The [paired execution test](../docs/acceptance.md#paired-execution-test) uses the same bundle on CPU FP32 and GPU FP32/FP16. The original exhaustive CPU search is retained as a control. No integer-only execution is implied.

## Indexed CPU fallback

The CPU reuses both banks, preprocessing, calibration weights and thresholds. At load time it folds batch normalization into convolutions, uses channels-last tensors and builds 512 balanced groups by recursive median splits along two-means directions. For each detail patch, search six groups (at most 336 candidates). Then search the full bank for the 3 × 3 neighborhoods of the eight highest weighted positions. The 256 px context search stays exhaustive. The generated index occupies RAM and adds no files to the native model.

[All CPU decisions](../benchmarks/edge/indexed.csv) used six threads on Ryzen 5 6600H, batch one and five warm-ups per product. Model p50/p95/max was 99.27/143.53/178.65 ms. PNG-to-decision time was 139.18/178.36/1034.80 ms, with 41 files at or above 200 ms. This is a warm inference target. Loading the model, queuing a frame and reading a file can add latency.

| Backend | Correct | Precision | Recall | F1 | Misses | False rejects |
|---|---:|---:|---:|---:|---:|---:|
| Exhaustive CUDA | 1645/1725 | 96.67% | 96.98% | 96.83% | 38 | 42 |
| Indexed CPU | 1645/1725 | 96.82% | 96.82% | 96.82% | 40 | 40 |

All four changes were rejections that became passes. Two good carpet samples (008 and 010) recovered. Grid glue 008 and tile gray_stroke 012 became missed defects. Accuracy is pooled. Some individual products remain below 95%. Keep each product under review until independently tested.

## Web station

For the [public demo](https://latkonazar.github.io/edge-anomaly-detection/) select **PatchCore Dual · Browser**. A Web Worker uses ONNX Runtime and a SIMD WebAssembly search. The INT8 graph expands its convolution weights to FP32. The FP32 comparison uses the original encoder and the same stored banks. Camera and upload pixels stay on the device. Samples include both input crops. The browser computes fresh decisions. Canvas resampling and screw alignment can differ from Pillow on live frames.

For native inference use the [local site files](../docs/acceptance.md#local-laptop-and-linux-container) and extract the native bundle as above. Use the same Python environment as the CLI. Omit STATION_CUDA on a CPU-only host.

```bash
STATION_DUAL=1 STATION_CUDA=1 .gpu/bin/python -m demo.app
```

Open [localhost](http://127.0.0.1:5050/), choose the recipe and **PatchCore Dual · GPU** or **PatchCore Dual · CPU**, then **INT8**. Allow a warm-up before starting the camera. The browser sends two RGB views to loopback. The server returns distances and weights. The interface combines scores and projects the highest responses onto the original frame. GPU video keeps up to three frames in flight, ignores stale replies and skips frames when full. CPU live allows two frames in flight. The browser-only worker handles one at a time. FPS counts completed updates. The percentile describes the rank among normal calibration scores. It cannot estimate a defect probability.

To regenerate the web assets after quality.deploy and the training steps above, run `.gpu/bin/python -m quality.dual_site artifacts/site`. The build command for the included WASM binary is at the top of web/dual.c (Zig 0.13). With Playwright Core installed, set CHROME to Chromium and CAMERA to an absolute path to a 30 FPS Y4M file. Run `node web/dual.cjs http://127.0.0.1:5050/ artifacts/check-` for the webcam, comparison, upload and 180-sample replay per enabled backend.

### CPU camera decisions

Select **PatchCore Dual · CPU**, **INT8**, then **Start camera**. The live CPU path starts with the 256 × 256 context view. The final Dual score is `hypot(detail, context)`, so it cannot be smaller than the context score alone. When the normalized context score exceeds the limit by more than 0.00001, the CPU can reject the frame immediately. It never accepts an item on the context view alone.

A **≥** sign marks a lower bound. In this case the overlay uses the context map and the normal percentile stays blank. Photos, the sample rail and the FP32 comparison still run both views. The camera allows up to two pending frames. It drops incoming frames when both slots are occupied.

[All CPU decisions](../benchmarks/edge/cpu_live.csv) matched the [previous indexed CPU replay](../benchmarks/edge/indexed.csv) on all 1,725 test images, including the same 40 misses and 40 false rejects. The CPU skipped detail for 714 images. The other 1,011 required both views. The average model time across the complete dataset fell from 103.78 to 62.36 ms. Serial throughput based on summed model time rose from 9.64 to 16.04 images/s. Camera transport, PNG decoding and final display are outside this estimate. The new timer includes input normalization and the context check.

| CPU live path | Images | Median | p95 | Maximum |
|---|---:|---:|---:|---:|
| Context rejection | 714 | 10.67 ms | 15.91 ms | 18.01 ms |
| Both views | 1,011 | 97.29 ms | 114.62 ms | 172.40 ms |
| All images | 1,725 | 87.76 ms | 110.00 ms | 172.40 ms |

We used the same seed-42 product banks and thresholds, Ryzen 5 6600H, six PyTorch threads, batch one and five warm-ups per category. Replay uses full-resolution MVTec files and the [original Dual framing](#method). The live counter measures completed decisions. A camera can supply frames faster than the detector finishes them.

[Camera frame log](../benchmarks/edge/cpu_video.csv) · Chromium, local bottle bank, 640 × 480 virtual input at 30 Hz, 30 seconds per run. Elapsed time includes preparation, loopback, queueing and scoring.

| Input | Decisions | Early rejects | Decisions/s | Elapsed median | p95 |
|---|---:|---:|---:|---:|---:|
| FFmpeg test pattern | 898 | 898 | 29.93 | 31.6 ms | 46.6 ms |
| Mixed bottle replay | 462 | 312 | 15.40 | 34.9 ms | 248.8 ms |

The test pattern is unlike a normal bottle, so all decisions finish early. The mixed loop alternates six good and six defective images from the published samples, holding each one for 15 frames. We resize each image to 480 × 480 with bilinear filtering, center it on white and encode as YUV420p. Frame sampling is load-dependent. The number of decisions per product varies. This trial measures throughput rather than classification accuracy.

With the camera server running, set CHROME to Chromium and use the following commands from the source checkout. For the synthetic trial, substitute the Y4M file from [the original camera test](../PROJECT.md#verify-the-browser-and-render-artifacts).

```bash
.gpu/bin/python -m quality.inspect --device cpu --live --replay artifacts/cpu-live.csv
.gpu/bin/python -m quality.cpu_camera artifacts/bottles.y4m
CAMERA="$PWD/artifacts/bottles.y4m" MODE=dual_cpu VIDEO_MS=30000 SHORT=1 node web/dual.cjs http://127.0.0.1:5050/ artifacts/mixed-
```

### High-rate CUDA station

**PatchCore Dual · GPU** with **INT8** uses the live CUDA path by default. Request a 60 FPS camera mode and keep a single product loaded. Hover over the FPS value to see the negotiated source rate. A 30 FPS camera supplies at most 30 distinct images per second. The rolling rate counts decisions applied to the matching frame and discards stale replies. Capture and display hardware can impose additional limits.

The model files, view sizes and thresholds stay fixed. RGB conversion and normalization run on the GPU. The detail bank is split into 512 balanced groups at load time. Each query selects 12 groups. We sort assignments by group, pack them into 64-row tiles, mask padding and reduce the maximum similarity across tiles. Grouping does not require copying per-group counts back to the host. A full scan refines the 3 × 3 neighborhoods around 32 peaks. The context scan stays exhaustive.

The first version missed a gray stroke on a tile and correctly recovered two normal carpets. We added an exhaustive detail rescan within ±5% of the decision threshold, reusing the same descriptors. This safeguard was introduced after error analysis on the test set. A stream of borderline parts can cost more time than the throughput trial. Set `STATION_EXHAUSTIVE=1` before starting the local server to use the original GPU path. The CLI keeps exhaustive CUDA as the default.

**Reproduction.** Use the seed-42 Dual bundles, PyTorch 2.6.0 CUDA 12.4, two host threads, RTX 3050 Laptop and Ryzen 5 6600H. Run the web tests separately from file replay, after starting the station. Set CHROME to the Chromium executable and install the dependencies in web/package.json. The synthetic camera loops 60 distinct frames from FFmpeg testsrc2 at twice their original rate.

```bash
OPENBLAS_NUM_THREADS=1 .gpu/bin/python -m quality.inspect --live --replay artifacts/live.csv
ffmpeg -loglevel error -f lavfi -i 'testsrc2=s=640x480:r=30' -frames:v 60 -f yuv4mpegpipe - | sed '1s/F30:1/F60:1/' > artifacts/60.y4m
CAMERA="$PWD/artifacts/60.y4m" MODE=dual_gpu MIN_FPS=45 VIDEO_MS=30000 node web/dual.cjs http://127.0.0.1:5050/ artifacts/live-
```

For the control, restart the station with exhaustive search, omit MIN_FPS and use a different output prefix. The video test counts completed decisions from the UI over 30 seconds after warm-up. The frame number tracks submitted frames. Dropped frames before submission are absent. Elapsed time covers input preparation, loopback, queueing, inference and score calculation. It excludes camera exposure and physical display refresh. Data from the virtual source measure throughput only.

[All 1,725 images](../benchmarks/edge/live.csv) produced the same binary decisions as exhaustive GPU inference with 93 near-threshold rescans. Model p50/p95/max was 14.03/25.62/35.91 ms including transfer, normalization and the initial decision check. All [180 web samples](../benchmarks/edge/live_web.csv) matched their live CLI decisions.

| 60 FPS source · 30 s | Updates | Updates/s | Elapsed median | p95 | Max |
|---|---:|---:|---:|---:|---:|
| Full search | 1049 | 34.97 | 76.9 ms | 83.6 ms | 97.6 ms |
| Indexed with rescans | 1744 | 58.12 | 29.8 ms | 45.1 ms | 54.8 ms |

[Paired source, per-frame logs](../benchmarks/edge/live_video.csv) · Both runs use the bottle bank and identical 60 FPS camera settings. The server permits three outstanding frames, so throughput can exceed the reciprocal of latency.

### Earlier web verification

[Chromium replay](../benchmarks/edge/dual_web.csv) used 12 published crops per product from the same seed-42 study. All 540 decisions matched their native references. Compare dual_gpu to exhaustive CUDA, dual_cpu and dual to indexed CPU. Elapsed times include category switches and first loads. These checks establish implementation agreement on samples only.

[Video timings](../benchmarks/edge/dual_video.csv) used the same laptop, virtual 640 × 480 input at 30 FPS, bottle recipe, Dual GPU, INT8 storage, warmed batch one. Set VIDEO_MS=30000, MODE=dual_gpu and SHORT=1 for this test. We counted displayed decisions via DOM updates. Elapsed time measures input preparation through scoring including loopback and queueing, excluding camera acquisition and screen refresh.

| 30 s trial | Updates | Updates/s | Model p95 | Elapsed p50 | Elapsed p95 | Elapsed max |
|---|---:|---:|---:|---:|---:|---:|
| Station alone | 899 | 29.97 | 25.49 ms | 47.6 ms | 58.9 ms | 99.3 ms |
| During a separate WASM replay | 742 | 24.73 | 25.76 ms | 97.5 ms | 119.7 ms | 473.0 ms |

The camera source is synthetic. This measures throughput only. A separate short test on GitHub Pages verified the camera, upload, precision comparison and eight published samples. The shared INT8 encoder, largest product bank file and metadata total 14,366,021 bytes on the website. Other products, runtime files, comparison models and sample images are extra.

## Method

1. Keep the original split of 2,900 fit normals, 729 calibration normals and 1,725 test images. Use one frozen ResNet-18 through layer 3 for both scales. Normalize RGB with ImageNet channel statistics and use bilinear interpolation.
2. Encode a 256 px full frame against the existing 1,024-vector coreset. The second view uses 640 × 640, except for a central 800 × 480 capsule crop and 960 × 320 screws. Estimate the screw axis from dark pixels and rotate the head to the right using the width of each end. Draw an equal number of detail patches per fit frame, at most 28,672 total. Store each normalized descriptor as signed bytes and normalize each stage again after loading.
3. Smooth each distance map over 3 × 3 cells. Downweight positions with high nominal error. Ignore one context border cell and three detail cells to reduce padding effects. Average the four strongest weighted errors per scale and divide by the nominal median of that score.
4. For the five texture categories only, multiply each scale score by its calibration map median divided by its current image median. This reduces sensitivity to global texture shifts. Combine the two scores by Euclidean norm.
5. Score every calibration normal with weights and median statistics estimated from all other calibration normals of the same product. Use the 95th percentile of those scores as the limit. Refit weights on all calibration normals and freeze the product bundle before replay.

## Evidence and limitations

[Per-image test decisions](../benchmarks/edge/relative.csv) · [Reloaded PNG replay](../benchmarks/edge/replay.csv)

The final run classified 1,645 of 1,725 test images correctly (95.36%). It missed 38 defects and rejected 42 normal items. Pooled defect precision was 96.67%, recall 96.98% and F1 96.83%. Macro image AUROC was 0.9811. Product accuracy varies. Twelve of 28 good carpets were rejected. Twelve defective capsules passed. The border mask can hide peripheral faults. Relative texture scoring can suppress a change that covers the whole surface.

This is an exploratory result on a repeatedly inspected test set. Error analysis informed preprocessing and the choice of scoring method. No test labels were used to fit the feature banks or calculate thresholds. The raw two-scale run got 1,632 correct. Compensating for global shifts with a clipped mean yielded 1,636. Cross-fitting with that correction yielded 1,638. Alternative experiments with background contrast, log standardization, lighting adjustment, spatial fusion and stride averaging yielded 1,634, 1,625, 1,633, 1,635 and 1,635 respectively. Only the final median correction plus cross-fitting is shipped here. Independent factory validation is required before deployment.


## Per-product comparison

Both detectors use the same 1,725 images. Edge 256 is the browser model measured in native ONNX Runtime. The last two columns count errors from the CUDA two-scale detector.

| Product | Images | Edge 256 | Two scales | Missed defects | False rejects |
|---|---:|---:|---:|---:|---:|
| bottle | 83 | 98.80% | 100.00% | 0 | 0 |
| cable | 150 | 97.33% | 94.00% | 4 | 5 |
| capsule | 132 | 74.24% | 90.15% | 12 | 1 |
| carpet | 117 | 82.91% | 89.74% | 0 | 12 |
| grid | 78 | 83.33% | 98.72% | 0 | 1 |
| hazelnut | 110 | 95.45% | 100.00% | 0 | 0 |
| leather | 124 | 92.74% | 98.39% | 0 | 2 |
| metal_nut | 115 | 94.78% | 98.26% | 0 | 2 |
| pill | 167 | 89.22% | 95.21% | 7 | 1 |
| screw | 160 | 56.88% | 91.88% | 9 | 4 |
| tile | 117 | 97.44% | 99.15% | 0 | 1 |
| toothbrush | 42 | 88.10% | 92.86% | 0 | 3 |
| transistor | 100 | 96.00% | 97.00% | 2 | 1 |
| wood | 79 | 89.87% | 93.67% | 2 | 3 |
| zipper | 151 | 94.70% | 94.70% | 2 | 6 |
