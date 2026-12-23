# Anomaly detection at 96 × 96 pixels on MVTec AD

Nazar Latko · Historical baseline · [Current study](../docs/paper.md) · [Reproduction](../PROJECT.md) · [Research index](../docs/README.md)

## Summary

The rebuilt PatchCore detector took about 5 ms per image on a laptop CPU. Its low latency came with a high miss rate. Rebuilding the PatchCore reference bank with quantized features raised macro F1 from 0.665 to 0.756, but pooled accuracy reached only 71.5%. We subsequently tested [larger images and two-scale retrieval](../docs/paper.md).

## Protocol

We trained a separate detector for each of 15 products. Of 3,629 good training images, 729 supplied calibration scores and 2,900 supplied training data. Calibration used every fifth sorted file in each category, starting at zero. The test split contained 1,258 defects and 467 good parts. Inputs were RGB with ImageNet normalization. The decision score was the maximum of the bilinearly upsampled map. Each export used its own 95th percentile of calibration maxima as the rejection threshold.

- **Student–Teacher.** One student predicted 384 standardized PDN-S features. The local score was the mean squared prediction error across channels.
- **EfficientAD variant.** A second head predicted autoencoder features. Training combined the hardest 1% of teacher residuals with reconstruction and agreement losses. We scaled the two maps by their respective training-set 99th percentiles before averaging them.
- **PatchCore.** ResNet-18 stages 2 and 3 produced a 12 × 12 grid. Farthest-first sampling in a 32-dimensional Gaussian projection selected 256 reference patches. Matching used exact Euclidean distances in the original 384 dimensions.

Both students used Adam for 12 epochs, learning rate 0.002, batch size eight and seed 42. Bottle training ran on CPU and the other products used CUDA. Static quantization used per-channel convolution weights and 32 training images for activation ranges. Retrieval stayed in floating point. Rebuilding the bank also changed the projection draw, which prevents isolating the effect of quantization alone.

## Localization example

| Input | Student–Teacher | EfficientAD variant | PatchCore |
|---|---|---|---|
| ![Bottle rim](../docs/input.png) | ![Student residuals](../docs/student-teacher.png) | ![Reconstruction and prediction errors](../docs/efficientad.png) | ![Patch distances](../docs/patchcore.png) |

**Figure 1.** FP32 responses for `bottle/test/broken_small/000.png`. Orange indicates higher scores relative to each detector’s threshold. These overlays come from the 96 px experiment. Source images © MVTec Software GmbH, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

## Accuracy, localization and cost

Image and pixel columns report macro AUROC. F1 and normalized area under the per-region overlap curve (AUPRO) also weight each category equally. AUPRO integrates overlap for eight-connected defect regions up to a background false positive rate of 0.30. Nearest-neighbor mask resizing can remove tiny defects. The timing percentiles pool 1,725 runs per model. File size is the mean ONNX size.

| Export | Image | Pixel | AUPRO | F1 | p50 ms | p95 ms | MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EfficientAD variant FP32 | 0.786 | 0.848 | 0.449 | 0.594 | 30.63 | 43.40 | 12.97 |
| EfficientAD variant FP16 | 0.786 | 0.848 | 0.449 | 0.594 | 30.80 | 43.49 | 6.49 |
| EfficientAD variant INT8 | 0.779 | 0.843 | 0.446 | 0.549 | 21.61 | 33.52 | 3.88 |
| PatchCore FP32 | 0.855 | 0.913 | 0.647 | 0.751 | 5.59 | 7.75 | 11.37 |
| PatchCore FP16 | 0.855 | 0.913 | 0.647 | 0.751 | 5.64 | 7.64 | 5.69 |
| PatchCore INT8 | 0.836 | 0.846 | 0.558 | 0.665 | 5.23 | 7.56 | 3.48 |
| PatchCore INT8 rebuilt | 0.834 | 0.901 | 0.624 | 0.756 | 5.26 | 7.58 | 3.48 |
| Student–Teacher FP32 | 0.827 | 0.864 | 0.475 | 0.655 | 29.19 | 33.84 | 11.01 |
| Student–Teacher FP16 | 0.827 | 0.864 | 0.475 | 0.655 | 29.23 | 33.29 | 5.51 |
| Student–Teacher INT8 | 0.817 | 0.860 | 0.463 | 0.630 | 20.02 | 26.23 | 2.80 |

[Aggregate measurements](../benchmarks/overall.csv) · [Training code](../train.py) · [Quantization](../quantize.py)

Rebuilt INT8 PatchCore averaged 93.0% precision and 69.0% recall across products. Mean category accuracy was 73.8%. With each image weighted equally, accuracy fell to 71.5%. Rejecting every part would reach 72.9% on this defect-heavy split while discarding every good part.

## Category analysis

Columns ST, EAD and PC give FP32 image AUROC for Student–Teacher, the EfficientAD variant and PatchCore. INT8 uses the original bank. Rebuilt uses quantized features for the bank. FP and FN count false rejects and missed defects for the rebuilt model.

| Product | N | ST | EAD | PC | INT8 | Rebuilt | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bottle | 83 | 0.988 | 0.974 | 0.985 | 0.896 | 0.994 | 1 | 1 |
| cable | 150 | 0.816 | 0.799 | 0.945 | 0.951 | 0.928 | 8 | 18 |
| capsule | 132 | 0.604 | 0.539 | 0.712 | 0.552 | 0.665 | 2 | 73 |
| carpet | 117 | 0.860 | 0.707 | 0.836 | 0.839 | 0.851 | 14 | 14 |
| grid | 78 | 0.804 | 0.673 | 0.572 | 0.577 | 0.542 | 2 | 43 |
| hazelnut | 110 | 0.875 | 0.826 | 0.968 | 0.968 | 0.969 | 1 | 13 |
| leather | 124 | 0.975 | 0.950 | 1.000 | 1.000 | 1.000 | 5 | 0 |
| metal_nut | 115 | 0.843 | 0.731 | 0.804 | 0.814 | 0.850 | 4 | 29 |
| pill | 167 | 0.770 | 0.731 | 0.740 | 0.528 | 0.768 | 1 | 96 |
| screw | 160 | 0.548 | 0.689 | 0.596 | 1.000 | 0.290 | 4 | 109 |
| tile | 117 | 0.959 | 0.938 | 0.986 | 0.988 | 0.976 | 1 | 4 |
| toothbrush | 42 | 0.703 | 0.661 | 0.867 | 0.850 | 0.881 | 0 | 10 |
| transistor | 100 | 0.845 | 0.777 | 0.926 | 0.924 | 0.933 | 1 | 7 |
| wood | 79 | 0.876 | 0.849 | 0.950 | 0.947 | 0.941 | 5 | 3 |
| zipper | 151 | 0.941 | 0.942 | 0.940 | 0.707 | 0.922 | 4 | 18 |

[Per-category measurements](../benchmarks/categories.csv). Rebuilding improved bottle AUROC from 0.896 to 0.994 but reduced grid AUROC from 0.577 to 0.542. The rebuilt model missed 109 defective screws. The [bottle pilot](study.md) alone would have missed this failure mode.

## Runtime boundaries

| Runtime | Images | Median ms | p95 ms | Maximum ms |
|---|---:|---:|---:|---:|
| CPU, rebuilt INT8 | 1,725 | 5.26 | 7.58 | 24.13 |
| [RTX 3050 Laptop, FP32](../benchmarks/gpu.csv) | 1,725 | 1.26 | 1.45 | 2.26 |
| [Chromium WASM, INT8](../benchmarks/browser.json) | 180 | 15.00 | 20.50 | 21.40 |

ONNX Runtime 1.32.0 used one CPU thread per process on a Ryzen 5 6600H. Three evaluation workers shared the host. CPU timings include interpolation after warm-up. GPU timing includes transfers, synchronization and resizing. Browser measurements cover session execution on 12 examples per product, using separate calibration and feature banks. These boundaries differ, so dividing the medians would give a misleading speedup.

The synthetic camera trial ran for five seconds at 30 frames/s. It did not measure physical exposure, actuator delay or sustained production throughput. The on-disk compression ratio of 3.27× fell short of the 4× target.

[Method references](../docs/paper.md#references) · [Original pilot in Ukrainian](study.uk.md)
