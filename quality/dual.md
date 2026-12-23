# Two-scale PatchCore • local CUDA profile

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
.gpu/bin/python -m quality.production
.venv/bin/python -m pytest -q
```

The published training and replay used an RTX 3050 Laptop 4 GB, PyTorch 2.6.0 CUDA 12.4 and seed 42. Calibration ran on CPU. The GPU uses FP16 arithmetic with INT8 storage of convolution weights and both banks. The largest single-product bundle is 14.284 MB on disk. Runtime memory includes expanded weights, buffers and activations. The [paired execution test](../docs/acceptance.md#paired-execution-test) uses the same bundle on CPU FP32 and GPU FP32/FP16. The Ryzen CPU exceeds the fallback budget. No integer-only execution is implied.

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
