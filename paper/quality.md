# Detector comparisons at 256, 448 and 560 pixels

Nazar Latko · [Main study](../docs/paper.md) · [Training instructions](../quality/README.md) · [Research index](../docs/README.md)

## Experimental design

We used the [same 15 product splits](../docs/paper.md#2-training-and-calibration) for each method. The compact variants share a frozen ResNet-18 teacher. Pooling stages two and three produced a 32 × 32 feature grid. The students used AdamW, batches of eight, seed 42 and 320 steps with bfloat16 autocast. Cosine decay lowered the learning rate from 0.002 to 0.0001. The EfficientAD variant used the hardest 410 local errors per batch alongside mean, reconstruction and agreement errors. PatchCore selected 1,024 representatives from at most 49,152 patches in a 64-dimensional projection.

The first DINOv2 experiments used ViT-S/14 tokens from blocks 8 and 12. Bank capacity increased from 32,768 vectors at 448 px to 65,536 at 560 px. Consequently the difference between these two runs cannot be attributed to resolution alone. The [later transformer study](../quality/vit.md) varies framing, calibration and fusion.

After 3 × 3 smoothing and spatial weighting, the mean of the four largest responses determined the image score. Unlike the later Dual model, these runs used the same held-out normals to estimate spatial weights and the score threshold. Test masks were resized to 96 × 96 by nearest neighbor and score maps by bilinear interpolation.

## Quality and latency

Image and pixel AUROC and F1 are category means. Accuracy and timing pool images. CPU rows use single-thread ONNX Runtime on Ryzen 5 6600H. Compact CUDA rows use FP32 and the DINOv2 rows use FP16 on RTX 3050 Laptop. GPU timing includes transfers and synchronization. Neither backend includes image decoding or the final decision. A dash indicates an unmeasured metric.

| Detector | Image AUROC | Pixel AUROC | Macro F1 | Accuracy | p50 ms | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PatchCore FP32 | 0.960 | 0.965 | 0.919 | 88.52% | 42.23 | 53.04 |
| PatchCore INT8 | 0.959 | 0.963 | 0.911 | 87.83% | 29.60 | 40.91 |
| Student–Teacher FP32 | 0.868 | 0.957 | 0.705 | 68.93% | 39.22 | 47.47 |
| Student–Teacher INT8 | 0.865 | 0.957 | 0.715 | 69.68% | 24.78 | 34.35 |
| EfficientAD variant FP32 | 0.871 | 0.950 | 0.770 | 72.17% | 45.03 | 54.51 |
| EfficientAD variant INT8 | 0.855 | 0.944 | 0.748 | 70.72% | 30.56 | 37.64 |
| PatchCore CUDA | 0.960 | — | 0.919 | 88.52% | 1.89 | 2.43 |
| Student–Teacher CUDA | 0.868 | — | 0.705 | 68.93% | 2.04 | 2.91 |
| EfficientAD variant CUDA | 0.871 | — | 0.770 | 72.17% | 2.69 | 3.64 |
| DINOv2 448 | 0.988 | 0.984 | 0.961 | 94.26% | 17.66 | 18.80 |
| DINOv2 560 | 0.990 | 0.986 | 0.968 | 95.13% | 31.09 | 34.47 |

[Aggregate measurements](../benchmarks/quality/overall.csv) · [CPU](../benchmarks/quality/cpu.csv) · [CUDA](../benchmarks/quality/gpu.csv) · [DINOv2 448](../benchmarks/quality/dino.csv) · [DINOv2 560](../benchmarks/quality/large.csv)

## Product-level errors

The first three detector columns show FP32 image AUROC. The last three report thresholded DINOv2 560 results. A high AUROC alone gives no assurance that the selected threshold will work for a product.

| Product | N | Student–Teacher | EfficientAD | PatchCore | 560 accuracy | Misses | False rejects |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bottle | 83 | 0.992 | 0.989 | 1.000 | 98.8% | 0 | 1 |
| cable | 150 | 0.874 | 0.938 | 0.997 | 96.0% | 2 | 4 |
| capsule | 132 | 0.782 | 0.763 | 0.968 | 93.2% | 9 | 0 |
| carpet | 117 | 0.923 | 0.740 | 0.976 | 88.9% | 0 | 13 |
| grid | 78 | 0.638 | 0.753 | 0.899 | 98.7% | 0 | 1 |
| hazelnut | 110 | 0.979 | 0.978 | 1.000 | 100.0% | 0 | 0 |
| leather | 124 | 0.997 | 0.951 | 1.000 | 100.0% | 0 | 0 |
| metal_nut | 115 | 0.973 | 0.989 | 0.996 | 98.3% | 0 | 2 |
| pill | 167 | 0.894 | 0.809 | 0.958 | 96.4% | 4 | 2 |
| screw | 160 | 0.469 | 0.434 | 0.788 | 83.8% | 23 | 3 |
| tile | 117 | 0.994 | 0.990 | 1.000 | 97.4% | 0 | 3 |
| toothbrush | 42 | 0.864 | 0.911 | 0.872 | 92.9% | 0 | 3 |
| transistor | 100 | 0.755 | 0.977 | 0.990 | 97.0% | 0 | 3 |
| wood | 79 | 0.989 | 0.998 | 0.989 | 92.4% | 0 | 6 |
| zipper | 151 | 0.891 | 0.843 | 0.964 | 96.7% | 1 | 4 |

Screws accounted for 23 of the 39 misses, capsules for nine. Carpet accounted for 13 of the 45 false rejects. The 560 px configuration classified 1,641 images correctly, only two above the minimum of 1,639 required to exceed 95%.

## Browser agreement

On 12 images per product, all 1,080 decisions agreed with their native CPU counterparts across three models and two precisions. These [Chromium measurements](../benchmarks/quality/browser.json) include conversion and inference on preloaded images. Rendering and downloads are excluded.

| Detector | FP32 median ms | FP32 p95 ms | INT8 median ms | INT8 p95 ms |
|---|---:|---:|---:|---:|
| PatchCore | 145.2 | 187.2 | 94.9 | 120.7 |
| Student–Teacher | 141.6 | 169.2 | 82.2 | 99.1 |
| EfficientAD variant | 150.8 | 191.1 | 94.4 | 123.3 |

## Quantization and bank size

The initial ONNX exports used 16 training frames to calibrate activations and per-channel convolution weights. Patch retrieval remained in floating point. A separate Edge experiment kept the first 704 of 1,024 reference vectors and stored them in INT8. The search dequantized those vectors. No convolution channels were removed.

| Configuration | Largest graph, MB | Accuracy | Median ms | p95 ms | Maximum ms |
|---|---:|---:|---:|---:|---:|
| FP32 256, one thread | 12.71 | 88.52% | 37.00 | 39.12 | 45.79 |
| FP32 256, four threads | 12.71 | 88.52% | 9.89 | 10.67 | 11.98 |
| Edge 256, four threads | 3.14 | 88.00% | 7.61 | 8.40 | 12.47 |
| Edge 192, four threads | 3.14 | 84.70% | 4.22 | 4.57 | 12.48 |

At four threads, the 256 px speedup was 1.30×. The faster 192 px configuration sacrificed 3.83 percentage points against FP32 256. The graph sizes exclude external calibration, postprocessing and the optional fault classifier. The [deployment study](../docs/acceptance.md) covers lighting, fault classification and the different storage boundary used for Dual.

[CPU runs](../benchmarks/edge/runs.csv) · [192 px ablation](../benchmarks/edge/small.csv) · [Method references](../docs/paper.md#references)
