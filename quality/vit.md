# DINOv2 and PatchCore on the same inspection line

[All profiles](../benchmarks/vit/results.csv) · [Predictions](../benchmarks/vit/decisions.csv) · [Changes versus PatchCore](../benchmarks/vit/paired.csv) · [Frozen replay](../benchmarks/vit/replay.csv)

## Design

We tested binary defect detection given a known product, with a separate bank and threshold for each of 15 products. The split stays fixed at 2,900 fit normals, 729 calibration normals and 1,725 test images. No defect labels enter training, bank construction, quantization or calibration. This is an exploratory benchmark. We studied earlier test errors and compared multiple configurations on the same test set. The best result needs confirmation on independent production data.

- **Original DINOv2.** Frozen ViT-S/14 tokens from blocks 8 and 12. Normalize each token vector by block, concatenate and compare with fit patches by cosine similarity. At 448 and 560 px the original banks hold up to 32,768 and 65,536 patches respectively. These runs use the existing 32 × 32 smoothed distance maps. The original limits use an in-sample calibration percentile.
- **Compressed DINOv2.** Use bilinear RGB with ImageNet normalization. Store linear and patch embedding weights as symmetric INT8 with a scale per output channel. Store remaining parameters in FP16. Keep up to 16,384 full-frame patches at 448 px and 32,768 detail patches at 672 px with signed INT8 and one scale per vector. Re-normalize each half of the vector after loading. Compute both views in FP16 on CUDA. The two banks are packaged together even for single-view scoring. Differences from the original profiles include bank size and map resolution, so they cannot be attributed to quantization alone.
- **Framing.** The detailed screw image is aligned by its dark silhouette and head width, then cropped to 1,008 × 336. The central capsule crop is 840 × 504. Other detail views use 672 × 672. These are known product recipes. The 448 px context is unchanged. No reflection or test-time label lookup is used.
- **Fusion.** Average the top four spatially weighted distances after 3 × 3 smoothing. Divide each view score by its nominal median, then take the Euclidean norm across views. The relative variant scales each texture view by its nominal median map distance divided by the current median. A uniform surface defect may be attenuated. Hybrid profiles add both [PatchCore views](dual.md) with their original border masks. No separately trained classifier selects models by product.
- **Calibration.** For each product, score each held-out normal with statistics from the other held-out normals. Take the 95th percentile of those scores and restore all calibration normals for estimating inference statistics. All experimental profiles use this procedure except the two original baselines. The 560_loo row isolates the effect of this change.
- **Hardware.** Ryzen 5 6600H, RTX 3050 Laptop 4 GB, seed 42, Python 3.12, PyTorch 2.6.0 CUDA 12.4, Transformers 4.57.3. Convolution and transformer weights remain frozen. Reported accuracy, precision, recall and F1 pool all images. AUROC averages the 15 product AUROCs equally.

## Reproduction

Start with the [GPU environment and original DINOv2 runs](README.md) and the [two-scale PatchCore protocol](dual.md). These commands rebuild the new profiles from local artifacts and the pinned DINOv2 checkpoint. Use a clean output directory when changing weights or preprocessing. The optional --resume flag assumes matching completed products.

```bash
.gpu/bin/python -m quality.vit
.venv/bin/python -m quality.vit_eval
.venv/bin/python -m quality.vit_report
```

## Reading the profile names

448 and 560 designate the original baselines. The pair uses both. The hybrid uses the original 560 view and the two PatchCore views. The q prefix denotes INT8 storage. q448 and q_detail score one view each. q_pair uses both DINOv2 views. q_relative and q_detail_relative add texture normalization. Both compressed hybrids include that normalization. q_detail_hybrid omits the full-frame transformer view and q_hybrid uses all four views.

## Results and interpretation

| Profile | Accuracy | Misses | False rejects | Macro AUROC |
|---|---:|---:|---:|---:|
| Original 560 | 95.13% | 39 | 45 | 0.9896 |
| 560 with cross-fitting | 94.96% | 43 | 44 | 0.9896 |
| Compact two-scale PatchCore | 95.36% | 38 | 42 | 0.9811 |
| DINOv2 detail with relative texture scores | 95.83% | 31 | 41 | 0.9887 |
| DINOv2 two views, Euclidean norm | 95.25% | 35 | 47 | 0.9922 |
| DINOv2 detail and PatchCore | 96.64% | 21 | 37 | 0.9882 |
| Four views, Euclidean norm | 96.93% | 18 | 35 | 0.9894 |
| **Four views, geometric mean** | **96.99%** | **17** | **35** | 0.9903 |

The strongest DINO-only accuracy came from a single detail view. The two-view transformer ranked anomalies well but its fixed normal-only limit gave more errors. Combining both encoders corrected 37 previous PatchCore errors and introduced nine. Both systems failed on 43 frames. Of 35 false rejects, ten were carpets. Five screws and five pills account for ten of the 17 missed defects.

We tried four extra fusion rules on the same four maps after the initial results. The maximum, median, mean of log scores divided by their nominal standard deviations and geometric mean got 1,642, 1,666, 1,669 and 1,673 correct, respectively. q_geometric takes the fourth root of the product of four positive normalized scores. The gain over the Euclidean norm is just one image. The model choice is exploratory and does not establish superiority on unseen data.

The 22.91 MB transformer checkpoint alone exceeds 15 MB. The single-view DINOv2 package includes both banks and takes up to 60.87 MB. The full hybrid takes up to 75.15 MB for one product, counting the common transformer once plus both DINO banks, the ResNet trunk and banks, and calibration. This is storage size. Runtime memory also includes expanded FP16 tensors and activations. The 14.28 MB PatchCore bundle remains the small-device candidate.

## Inspect and verify

From the extracted research bundle or a trained checkout, select a known product. Use the full repository and local MVTec AD images for the replay and gallery commands.

```bash
.gpu/bin/python -m quality.vit_infer --profile q_geometric --category bottle --inspect /path/to/bottle.png
.gpu/bin/python -m quality.vit_infer --profile q_detail_relative --category bottle --inspect /path/to/bottle.png
.gpu/bin/python -m quality.vit_infer --profile q_geometric --replay benchmarks/vit/replay.csv
.gpu/bin/python -m quality.vit_gallery artifacts/dino-audit.html
```

The gallery shows all 89 cases where either PatchCore or the hybrid was wrong. Ground truth outlines and the scores of the three systems are shown separately. Heatmaps depict the detail view of each encoder, independently scaled to its own maximum. They locate high distances within a frame and are unsuitable for comparing severity across frames.

## Sensitivity to product mix

Against two-scale PatchCore, the geometric hybrid increased the number of correct decisions for ten products and tied for five. It exceeded 95% within 11 of 15 categories. The largest gain was nine additional correct decisions on capsules. Removing any one product from the totals, while leaving every prediction fixed, gives a pooled improvement of 1.19–1.80 percentage points. This check measures sensitivity to product mix only. It does not test recognition of unknown products.

## Replay timing

After reloading the geometric hybrid, all 1,725 scores and decisions matched the initial evaluation exactly. The RTX 3050 Laptop model path including transfers took 72.39 ms median, 81.44 ms p95 and 94.03 ms maximum after five warm-ups per product. The full PNG-to-decision path took 124.54 ms median, 441.70 ms p95 and 1,392.50 ms maximum. All file measurements exceeded 100 ms. Other disk and CPU activity, including archive creation, overlapped this replay. These timings exclude model loading, camera capture, display and actuation. An isolated end-to-end deployment benchmark is still required.
