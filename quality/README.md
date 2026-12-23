# Higher-resolution experiment

[Detector comparison](../paper/quality.md) · [Main study](../docs/paper.md) · [All results](../benchmarks/quality/overall.csv) · [Online inspection](https://latkonazar.github.io/edge-anomaly-detection/)

[DINOv2 experiments](vit.md) compare 17 profiles, including two-view retrieval and score fusion with PatchCore. The highest exploratory accuracy was 96.99% on CUDA.

[Two-scale PatchCore](dual.md) achieved 95.36% pooled binary accuracy with INT8 storage on both CUDA FP16 and indexed CPU FP32. It is the default web detector. See the [station setup](dual.md#web-station) for native inference.

The compact browser detectors operate at 256 px and share a ResNet-18 representation. DINOv2-S/14 at 448 and 560 px is a separate GPU-only retrieval reference. Its larger feature bank and transformer exceed the small-model budget. The earlier 96 px profile remains available for live video.

## Start with the published models

The gh-pages branch contains the deployable graphs, category metadata and sample images. Use the online station or clone that branch and serve it from localhost. Select the product before opening a photo. **Run all three** freezes one frame, then shows three independent predictions and heatmaps. A ratio above 1 indicates rejection. Ratios do not represent probabilities.

## GPU reference on one product

Use Linux with Python 3.12, uv, curl and an NVIDIA GPU. Run commands from the repository root. Local model files and banks are ignored by Git. The first inspection creates a memory from training images and a threshold from held-out normal images. Subsequent calls load that bank. Rebuild the bank after changing the source data, encoder or preprocessing.

```bash
uv venv --python 3.12 .gpu
uv pip install --python .gpu/bin/python torch==2.6.0+cu124 torchvision==0.21.0+cu124 --extra-index-url https://download.pytorch.org/whl/cu124
uv pip install --python .gpu/bin/python -r requirements.txt transformers==4.57.3
.gpu/bin/python data/download.py bottle
.gpu/bin/python -c 'from quality.cache import cache; cache("bottle")'
.gpu/bin/python -m quality.reference --large --category bottle --inspect data/mvtec/bottle/test/good/000.png
```

Omit --large for the 448 px model. Use only trusted local artifacts. The [encoder weights](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056) and configuration are pinned by revision and SHA-256.

## Full reproduction

Prepare the CPU and GPU environments and run the [baseline pipeline](../PROJECT.md) once to obtain the dataset, pretrained ResNet and original fast demo assets. Install transformers in the GPU environment as above. These commands replace local measurement files. The report uses one seed. Run each experiment in a clean checkout if comparing configurations.

```bash
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m quality.cache
.gpu/bin/python -m quality.train
for model in patchcore student_teacher efficientad; do
  python -m quality.run "$model" &
done
wait
.gpu/bin/python -m quality.gpu
.gpu/bin/python -m quality.reference
.gpu/bin/python -m quality.reference --large
for run in cpu gpu dino large; do python -m quality.metrics "$run"; done
python -m quality.edge
.gpu/bin/python -m quality.compact
.gpu/bin/python -m quality.families
python -m quality.family_eval
python -m web.build artifacts/site web/node_modules
python -m demo.app
```

In a second shell with CHROME set to the local Chromium binary, run the browser audit and recompute the result tables. The browser audit executes 1,080 sample decisions and tests an upload and mobile layout. CPU timings vary under load. Browser results are illustrative and may differ across WebAssembly implementations.

```bash
source .venv/bin/activate
node web/quality.cjs http://127.0.0.1:5050/ artifacts/browser.json
cp artifacts/browser.json benchmarks/quality/browser.json
python -m quality.report
python -m pytest -q
uv pip install reportlab==5.2.0
python -m paper.cards artifacts/cards.pdf
```

## Reading the evidence

- Per-image CSV files contain scores, true binary labels, graph timings and decisions. The pooled column weights images equally. AUROC, F1, precision, recall and the accuracy column give each category equal weight.
- CPU measurements use ONNX Runtime on Ryzen 5 6600H. GPU measurements use a 4 GB RTX 3050 Laptop. Compact CUDA runs use FP32. DINOv2 uses FP16. Benchmarks exclude image decoding and camera transport.
- Students see only fit normals. Weighting and the 95th-percentile limit use the same held-out calibration normals. Test masks are evaluated at 96 px to preserve comparability with the pilot. Each run includes threshold recalibration.
- The 560 px run changes resolution and bank capacity together. The test set had already been examined. Validate on independent camera captures before production use. The separate synthetic fault classifier is exploratory. Its suggestions do not control sorting.

## Edge validation

Read the [acceptance matrix](../docs/acceptance.md) for deployment results, settings and limitations. The 192 px ablation is offline only. The station defaults to Dual. Selecting Edge 256 pairs its INT8 graph with the original 256 px FP32 comparator. Legacy measurements in benchmarks/quality remain unchanged.

With playwright-core installed, set CHROME to Chromium and CAMERA to the absolute path of a synthetic 30 FPS Y4M file. Run `node web/edge.cjs http://127.0.0.1:5050/ artifacts/check` to exercise paired precision, 180 samples, mobile width, camera and recording. The local routes also run when detected. The script saves an array of product, test path, binary decision, score and family hint plus a screenshot. Compare the decisions with the edge rows of benchmarks/edge/decisions.csv.
