> Historical bottle pilot. [Full 15-category paper](inspection.pdf) · [Frozen pilot measurements](https://github.com/LatkoNazar/edge-anomaly-detection/tree/9ee737a/benchmarks/bottle)

# When smaller models miss defects
## A CPU comparison of distillation and patch retrieval on MVTec AD bottles

**Technical report · Pilot study · Nazar Latko’s edge anomaly detection project**

### Abstract

We measured whether reducing ONNX storage preserves visual inspection quality at batch size one. On 83 test images, a compact PatchCore implementation localized defects best and required 5.07 ms per image at the median in FP32. FP16 retained its image decisions. Static INT8 convolution quantization reduced its file size by 69% but increased false negatives from one to eight. The same quantization procedure preserved the EfficientAD variant’s F1. These findings motivate checking retrieval quality after quantization independently of the convolutional backbone’s speed.

### 1. Experimental question

A reject gate needs an image decision. A reviewer also needs a defect location. Do these goals favor the same detector, and does storing weights at lower precision change the answer? We compare deployable pipelines, with differences in backbone and training budget. This design cannot isolate the causal effect of architecture alone.

### 2. Data and protocol

The [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) bottle category contains 209 normal training images. We reserved every fifth file in sorted order, starting at index zero, for 42 calibration images. The remaining 167 normals supplied training, memory selection and INT8 activation ranges. We found 292 distinct image file hashes across training and test. The test split contains 20 normal and 63 defective images covering small breaks, large breaks and contamination.

All images were converted to RGB, resized bilinearly to 96 × 96 and normalized using ImageNet channel statistics. We resized masks using nearest neighbors. Each exported graph produces a spatial score map. After bilinear interpolation to input size, the maximum pixel score supplies the image ranking. A score strictly above the 95th percentile of the 42 held-out normal maxima triggers rejection. Each export has its own threshold. This quantile does not guarantee a 5% test false-positive rate.

### 3. Models

- **Student–Teacher.** Following the prediction-error principle of [Bergmann et al.](https://arxiv.org/abs/1911.02357), a single convolutional student regresses a frozen PDN-S teacher’s 384 standardized channels. Mean squared residuals form a 16 × 16 map. This baseline omits ensemble uncertainty.
- **EfficientAD adaptation.** Inspired by [Batzner et al.](https://arxiv.org/abs/2303.14535), the student predicts a second set of channels matching an autoencoder. The objective adds the mean of the largest 1% of teacher residuals, the autoencoder’s feature reconstruction loss and its agreement loss with the second student head. We average the two inference maps after dividing each by its fit-set 99th percentile. We use a smaller student and decoder, without auxiliary natural-image penalty training or the original augmentation recipe.
- **PatchCore adaptation.** Following [Roth et al.](https://arxiv.org/abs/2106.08265), we pool ResNet-18 layer 2 and 3 features over 3 × 3 neighborhoods and concatenate them on a 12 × 12 grid. Greedy farthest-first selection in a 32-dimensional Gaussian projection picks 256 reference vectors from 24,048 patches. Inference uses exact Euclidean nearest-neighbor distance in the original 384 dimensions. We omit neighborhood reweighting.

Both students trained for 12 epochs with Adam, learning rate 0.002, batch size eight and seed 42. Patch selection also used seed 42. [Training code](../train.py) checks the digests of the [Anomalib teacher](https://github.com/open-edge-platform/anomalib/releases/tag/efficientad_pretrained_weights) and [Torchvision ResNet-18](https://download.pytorch.org/models/resnet18-f37072fd.pth).

### 4. Deployment and measurement

We exported ONNX opset 17. FP16 retains float input and output. The CPU provider can promote operations to FP32. INT8 uses static QDQ, per-channel signed weights and signed activations for Conv nodes calibrated on the first 32 fit images. Retrieval and the reference bank retain floating point. We did not rebuild the bank with quantized features.

Each model ran in a separate Linux process on an AMD Ryzen 5 6600H with ONNX Runtime 1.32.0, one intra-op thread and batch size one. Threshold calibration warmed the session. We timed one pass over 83 files, including map interpolation and excluding decoding, normalization and UI. FPS is 1000 divided by mean latency in milliseconds. Peak RSS in the [summary](../benchmarks/bottle/summary.csv) includes Python, data and metric computation. It cannot be interpreted as model-only memory.

We report image and pooled pixel AUROC, defect-class F1 and normalized area under per-region overlap up to 0.30 background false-positive rate. Each eight-connected defect region receives equal total positive weight. Small defects may vanish during mask resizing.

### 5. Results

| Model | Image AUROC | Pixel AUROC | AUPRO | F1 | p50 ms | p95 ms | FPS | MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| efficientad_fp32 | 0.974 | 0.884 | 0.614 | 0.952 | 28.519 | 28.966 | 35.018 | 12.973 |
| efficientad_fp16 | 0.974 | 0.884 | 0.614 | 0.952 | 28.547 | 29.170 | 34.978 | 6.494 |
| efficientad_int8 | 0.975 | 0.899 | 0.637 | 0.952 | 19.513 | 19.980 | 51.052 | 3.882 |
| patchcore_fp32 | 0.985 | 0.963 | 0.800 | 0.984 | 5.068 | 5.207 | 197.031 | 11.367 |
| patchcore_fp16 | 0.985 | 0.963 | 0.800 | 0.984 | 5.101 | 5.203 | 195.740 | 5.693 |
| patchcore_int8 | 0.896 | 0.946 | 0.727 | 0.894 | 4.631 | 4.728 | 216.006 | 3.476 |
| student_teacher_fp32 | 0.988 | 0.872 | 0.600 | 0.976 | 27.356 | 27.544 | 36.540 | 11.008 |
| student_teacher_fp16 | 0.988 | 0.872 | 0.600 | 0.976 | 27.570 | 27.775 | 36.305 | 5.509 |
| student_teacher_int8 | 0.981 | 0.896 | 0.643 | 0.968 | 18.279 | 18.930 | 54.386 | 2.800 |

**Image ranking and localization diverge.** Student–Teacher led PatchCore by 0.0032 image AUROC in FP32. A paired, class-stratified percentile bootstrap with 5,000 resamples gave a 95% interval of −0.0175 to +0.0262 for that difference. The image ranking is uncertain. PatchCore’s observed AUPRO advantage was 0.2001.

**Quantization changed the rejection pattern.** PatchCore FP32 missed contamination 019 and rejected normal 006. INT8 missed four small breaks and four contaminated bottles and rejected five normals. The paired image AUROC change was −0.0889 (95% interval −0.1563 to −0.0365). One hypothesis is that quantizing the query extractor shifts features relative to the frozen FP32 bank. Rebuilding the bank from quantized activations would test that explanation.

**Storage and speed differ.** PatchCore FP16 halved storage with nearly unchanged median latency. The EfficientAD variant fell from 28.52 to 19.51 ms in INT8 with the same six classification errors. The two distillation graphs include their teachers at inference, which helps explain why their small students alone do not predict latency.

### 6. Scope and conclusion

For this bottle setup, PatchCore FP16 offers a useful combination of localization, file size and latency. A decision based solely on the smallest file would select Student–Teacher INT8. Neither choice has been validated on an embedded board. One category, a small negative class, one training seed, low resolution and one timing pass limit generalization. Bootstrap intervals capture test-image sampling only. A larger study should repeat across categories, seeds and devices, record energy use, and compare recalibrated feature banks.

[Per-image observations](../benchmarks/bottle) · [Bootstrap code](../benchmarks/uncertainty.py) · [Reproduction instructions](../README.md#run-the-demo) · [Українською](study.uk.md)
