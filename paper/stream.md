# Can mixed normal images form their own PatchCore banks?

[Group assignments](../benchmarks/stream/groups.csv) · [Stream prefixes](../benchmarks/stream/growth.csv) · [Fold results](../benchmarks/stream/folds.csv) · [Individual decisions](../benchmarks/stream/predictions.csv) · [Fixed graph baseline](../benchmarks/stream/fixed/)

**Scope.** We simulated one conveyor by shuffling MVTec AD still images. Normality of the reference stream is assumed. Category labels and the number of categories are unavailable to grouping, bank construction, calibration and inference. Folder names are used by the benchmark harness to reproduce the pre-existing splits, exclude an entire category for the novelty trials and audit outputs. The detector never ingests test frames into memory. Discovery is recomputed on batches and prefixes. Rejection puts a frame in a review queue conceptually and does not enroll a new product. A continuously updating system with contaminated reference frames and a shared physical background remains untested.

## Discovery

Use frozen ResNet-18 descriptors as in the [patch study](consensus.md), PyTorch 2.6 CUDA 12.4 on RTX 3050 Laptop, RGB bilinear 256 × 256 and ImageNet normalization. Average the 1,024 FP16 descriptors in FP32 and normalize the resulting 384-vector. Shuffle 2,900 fit images with NumPy seed 42. Connect each image to its k cosine-nearest images and take undirected connected components. Label IDs have meaning only within a snapshot.

The initial k=10 graph produced 18 pure groups, splitting toothbrush into three and pill into two. We explored neighborhood sizes and stability on training data. The second algorithm chooses the partition of highest cosine silhouette among k = 4, 8, 16, 32, 64 using fit vectors alone. It skips single-group candidates and falls back to one group if none qualify. The second study is exploratory because we saw the first evaluation before refining the algorithm. No test labels enter grouping or threshold estimation.

| Fit prefix | Groups across seeds 42–44, adaptive graph |
|---|---|
| 128 | 12–14 |
| 256 | 14–16 |
| 512 | 14–15 |
| 1,024 | 14–15 |
| 2,048 | 14–15 |
| 2,900 | 15 |

All three full orderings gave ARI and NMI of 1.0. They contain the same images. These runs check order sensitivity, not independent generalization. Rare products can merge into unrelated components when they have fewer examples than the chosen neighborhood. The full pairwise graph uses quadratic memory.

## Inspection

For each component sample at most 49,152 patch candidates with NumPy seed 42, then select 1,024 by farthest-first traversal in a seeded 64-dimensional Gaussian projection (seed 42). Assign 729 separate normal calibration images to nearest mean component vectors by cosine. Compare each query against every eligible bank in FP16. Use the [median ratio and proxy threshold](consensus.md) with component IDs in place of names. A ratio above 1 takes precedence and yields a novelty candidate. Otherwise use the selected bank's squared distance map after a 3 × 3 mean filter with replicated borders. Scale each location by the square root of twice the global calibration mean divided by the sum of global and location means. Divide the mean of the four highest values by its calibration p95. Above 1 means defective.

| All categories available | Fixed k=10 | Adaptive |
|---|---:|---:|
| Correct decisions / 1,725 | 1,228 | 1,474 |
| Defects correctly flagged / 1,258 | 834 | 1,072 |
| Defects called novel | 306 | 70 |
| Defects passed as good | 118 | 116 |
| Good called novel / 467 | 20 | 0 |
| Good called defective | 53 | 65 |

The adaptive bank choice agreed with the true product on 1,724 images before rejection. The exception was bottle/broken_large/003, routed to hazelnut then rejected. Of 116 missed defects, 63 were screws. Of 70 false novelty alerts, 23 were metal nuts and 16 were bottles. Correct routing is insufficient for reliable defect detection.

In 15 separate experiments we removed each product from fit and calibration before grouping. Each yielded 14 banks. All 1,725 held-out frames were rejected across the 15 trials. Macro AUROC for unknown vs defective known products was 0.99670. Repeated known frames across folds are correlated. The 85.45% accuracy above refers to the all-known trial only. The gallery pairs this trial with each image's own held-out trial.

## Reproduction

Follow [GPU environment setup](../quality/README.md) through quality.cache for all products and obtain the pretrained ResNet weights. Run from the repository root. Use an empty artifacts/quality/stream directory when changing data, ordering or encoder. Cache keys identify ordered membership within a run.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.gpu/bin/python -m quality.stream_cache
.gpu/bin/python -m quality.stream_banks --fixed
.gpu/bin/python -m quality.stream --fixed
.gpu/bin/python -m quality.stream_banks
.gpu/bin/python -m quality.stream
.gpu/bin/python -m quality.stream_gallery artifacts/gallery.html
.venv/bin/python -m pytest -q
```

The offline Ukrainian gallery contains MVTec images and annotations under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The local field is scaled in units of the bank defect threshold, clipped at 2.55 for visualization, and interpolated from 32 × 32 to 256 × 256. Colors show distances, not gradients or calibrated pixel probabilities. Optional cyan contours come from the human annotations. Images are excluded from the source distribution.
