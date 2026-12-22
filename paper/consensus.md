# Can a local defect be distinguished from an unfamiliar product?

On MVTec AD, median patch distance separates held-out products from defective known products with **0.99743 macro AUROC**. The largest four distances alone give 0.85018. This experiment tests novelty rejection given grouped normal references. It does not learn product groups from an unlabeled stream or certify that a rejected product is safe.

[All folds](../benchmarks/consensus/folds.csv) · [Median decisions](../benchmarks/consensus/predictions.csv)

## Protocol

Each of 15 folds removes one category from every lookup and calibration step. Independent columns are cached once. No fitted parameter is shared across categories except a frozen ImageNet encoder. For each known product, sorted normal training images at indices 0, 5, 10, … are reserved for calibration. Across the full dataset this gives 2,900 fit and 729 calibration images before exclusions. Evaluation uses all test images of the hidden product (good and defective) as positives and **only defective** test images from the other 14 as negatives. Known good images are separately audited. Each image is unknown once and known 14 times. Folds overlap. All averages weight folds equally.

On an RTX 3050 Laptop GPU, PyTorch 2.6 CUDA 12.4, PIL RGB bilinear 256 × 256, ImageNet normalization, frozen ResNet-18 stages 2 and 3, pooled and individually L2-normalized, produce 1,024 descriptors of dimension 384. Each bank contains 1,024 normal patches from the existing farthest-first coreset (seed 42). We compute FP16 squared distances as 4 − 2 times the maximum dot product, then aggregate in FP32 without spatial smoothing. For each bank, divide the median patch distance by the 99th percentile of its own calibration medians. The smallest ratio selects the bank.

**Threshold matters.** Rejecting above 1 flags 50.01% of known defects as unknown. For a more useful operating point, take each known calibration image, exclude its own bank as well as the hidden bank, and record its best remaining ratio. Let q be the first percentile of these simulated unknown scores. Reject above √max(1, q), the geometric midpoint between 1 and the lower tail of simulated unknowns. No test scores or defect labels enter this calculation. This is an exploratory protocol on a previously examined dataset.

## Results

| Score | Macro AUROC | Unknown recall | Known defects called unknown |
|---|---:|---:|---:|
| Median, proxy threshold | 0.99743 | 100% | 5.10% |
| Global cosine distance to mean descriptor, proxy | 0.98295 | 100% | 10.06% |
| Median with foreground heuristic, proxy | 0.99680 | 100% | 7.65% |
| Lower quartile, proxy (exploratory follow-up) | 0.99859 | 100% | 7.50% |
| Pooled banks, single calibration p99 | 0.99001 | 97.75% | 10.36% |

All 1,725 unknown images cleared the median proxy threshold. For known defects, 897 of 17,612 repeated decisions were false novelty alerts, affecting 65 of 1,258 distinct images. Flipped nuts accounted for 322 decisions and large bottle breaks for 154. Known good products triggered 12 alerts in 6,538 decisions, all from one image. The weakest held-out categories by AUROC were capsule (0.98426) and toothbrush (0.98576). The nearest bank matched the known defective product in 99.92% of cases before rejection. A rejection should trigger review, never automatic enrollment. These metrics do not measure downstream defect detection accuracy.

The foreground test keeps query patches whose mean RGB colour is more than 40 Euclidean units from the median border patch colour. It falls back to the full frame below 103 patches. Reference banks remain unchanged. This is a background heuristic, not a contour detector. MVTec includes textures and product-specific capture conditions. A shared belt with changing poses and similar product variants remains untested. Pooled search permits patches from different banks to explain one image, though bank construction still uses product labels.

## Reference scarcity

Uniformly sample 1,024 patches without replacement per product, holding bank capacity fixed. Use nested random image subsets for seeds 42, 43 and 44. Average across 45 seed-fold pairs per row. Full fit ranges from 48 to 312 images per product. The primary coreset above uses a different selection algorithm.

| Fit images per product | Raw median AUROC | Calibrated AUROC | Unknown recall | Known defects called unknown |
|---|---:|---:|---:|---:|
| 1 | 0.97719 | 0.93736 | 89.46% | 20.71% |
| 5 | 0.98949 | 0.99174 | 99.98% | 14.65% |
| All | 0.99178 | 0.99677 | 100% | 8.24% |

Only raw AUROC requires no additional calibration images. Proxy threshold results always retain the separate calibration split. With a single reference the calibrated median trails the global baseline (0.97910 AUROC). More references help here, but the minimum useful count depends on pose diversity.

## Reproduce

Follow [the GPU setup](../quality/README.md) through quality.cache and quality.train for all products, then run from the root.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .gpu/bin/python -m quality.consensus_cache
.venv/bin/python -m quality.consensus
.venv/bin/python -m pytest -q
```

In folds.csv, auc_good and auc_bad restrict the unknown side to good and defective products respectively. Both use known defects as negatives. route_bad is assigned before rejection. Raw scores have no operating threshold. In predictions.csv, proxy_rejected uses proxy_threshold and rejected uses 1. Decisions precede CSV rounding.
