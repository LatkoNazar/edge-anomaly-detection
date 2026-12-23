# Incremental enrollment and a paired audit of failure cases

[Conveyor replay with delayed enrollment](return-line.md)

[Decisions](../benchmarks/online/predictions.csv) · [Holdouts](../benchmarks/online/folds.csv) · [Order and radius sensitivity](../benchmarks/online/orders.csv) · [Enrollment events](../benchmarks/online/events.csv) · [Final membership](../benchmarks/online/membership.csv)

## Results on the same 1,725 test frames

| All categories enrolled | ResNet-18 | Incremental DINOv2 |
|---|---:|---:|
| Correct bank before rejection | 1,724 | 1,725 |
| Correct decisions | 1,474 (85.45%) | 1,584 (91.83%) |
| Defects passed as good | 116 | 43 |
| Defects flagged as unfamiliar | 70 | 44 |
| Good flagged as defective | 65 | 54 |

[Paired category counts](../benchmarks/online/paired.csv) · [All 325 frames with at least one error](../benchmarks/online/errors.csv)

DINOv2 fixed 184 of 251 previous errors. It still failed on 67 and made 74 new errors. Of 116 old misses, 91 became true detections and 25 remained misses. Another 18 defects were newly passed. Metal nut errors fell from 29 to 2, while tile errors rose from 12 to 29. Of the 43 missed defects, 21 were screws and 11 capsules. A missed defect and an unfamiliarity alert have different operational consequences. Do not automatically accept or enroll an unfamiliar object.

With all categories present, using only patch novelty would have labeled 107 known defects unfamiliar. The global gate alone would have flagged 102. Requiring agreement reduced this to 44. The main rule detected all 1,725 held-out frames as unfamiliar across the 15 folds, with macro AUROC 0.9999991 against known defects. This ranking measure does not capture the false novelty rate at the chosen threshold.

### Why keep the two gates?

* **metal_nut/flip/008** moved from unfamiliar to defective. Global novelty 0.956 kept the product familiar despite patch novelty 1.624. Local severity 1.600 flagged the defect.
* **bottle/broken_large/003** moved from the hazelnut bank to the bottle bank. Both methods still rejected it as unfamiliar. Global novelty 1.383 and patch novelty 3.334 overrode local severity 3.960.
* **screw/thread_side/000** still passed. Its local severity was 0.831. Changing the novelty rule cannot repair this miss.

### A higher threshold helped known products at a cost

A follow-up [threshold study](../benchmarks/online/proxy.csv) replaces the global gate radius at inspection with the first percentile of runner-up distances among normal calibration frames, recomputed per fold. Group membership and patch scores remain frozen. This improves the all-known accuracy to 93.74%, resolving 33 of 44 false novelty calls, including the large bottle break. But it recognizes only 1,497 of 1,725 held-out images as unfamiliar (86.78%). All 132 hidden capsules and 96 of 160 hidden screws become defect calls. None pass as good. We retain the original rule. [Changed decisions](../benchmarks/online/proxy_changes.csv) include repeated known cases across folds.

## What changed

Compare the [ResNet-18 experiment](stream.md) on identical MVTec AD image IDs against DINOv2-S/14 at 560 px. The encoder, resolution, reference budget, grouping, routing and novelty rule all change together. This is an exploratory system comparison on a previously inspected test set. It cannot isolate a backbone effect.

Images use PIL bilinear RGB and ImageNet normalization. A frozen FP16 DINOv2 on an RTX 3050 Laptop GPU (PyTorch 2.6 CUDA 12.4) provides 1,600 patch descriptors from separately normalized layers 8 and 12, without CLS. A global descriptor is their normalized mean. Cache 256 patches per fit frame without replacement (NumPy seed 42 plus the offset of each 24-image chunk). Keep all query patches. The harness still uses the same fit, calibration and test splits as before.

## Enrollment without category names

For each arriving normal frame, find previous global descriptors within cosine distance 0.05. Start a candidate if none match. Otherwise append to the matched component, merging any components bridged by the frame. Confirm at three members. Each new frame scans prior descriptors once. The index grows linearly and total comparison work grows quadratically. The method can join unrelated products through a chain of similar examples. The primary radius was chosen on training data during development, not learned automatically. As a baseline we also tried matching only the current centroid.

Seed 42 determines the main shuffled order. Seeds 43 and 44 check order sensitivity using the same images. Connected components of the same radius graph should agree regardless of order. The last confirmation event can include temporary subgroups that later merge. Events use IDs at the time of confirmation. Membership uses final IDs. The experiment enrolls normal examples incrementally, then materializes up to 65,536 patch vectors per bank (seed 42) and calibrates once. It never enrolls inspection frames. This does not validate learning from untrusted or defective arrivals.

## Inspection

Route to the bank containing the nearest global reference. In calibration only, also retrieve the runner-up bank as a proxy for unfamiliarity. Calibration uses the 729 reserved normals before exclusions. Compute the following ratios.

* Global novelty is the nearest cosine distance divided by 0.05.
* Patch novelty uses the lower median of 1,600 patch distances to the routed bank (2 minus maximum dot product), divided by its calibration p99. Divide again by the square root of the larger of 1 and the p01 of normalized runner-up medians.
* Local severity uses the 3 × 3 smoothed map resized to 32 × 32. Apply the spatial weights and top-four p95 calibration from the [DINO reference](../quality/README.md).

Both novelty ratios must exceed 1 for a review as unfamiliar. Otherwise local severity above 1 flags a defect. Scores are ratios, not probabilities. A product is excluded from both enrollment and calibration for each of the 15 holdouts. No test annotations affect thresholds. Known frames repeat across folds. Deployment on a real conveyor, latency and edge memory limits have not been validated for this pipeline.

## Enrollment observations

All three permutations end with 15 pure groups and adjusted Rand index 1.0. Radii from 0.05 through 0.10 in the audited grid give the same final partition. Radius 0.025 yields 33 components, of which only 23 reach support. With centroid-only updates at radius 0.20 and seed 42, the stream ends with just 13 groups. For the linked method at 0.05, seed 42 records 16 confirmation events including a temporary second grid component. The final confirmation at frame 403 is toothbrush. These numbers describe enrollment, not defect accuracy after 403 frames. The FP16 bank tensors alone occupy 1,066.5 MiB in the all-known trial, excluding the encoder, search index and runtime buffers.

## Severe damage versus novelty

[All decisions originally flagged as unfamiliar](../benchmarks/online/damage_alerts.csv) · [Operating points](../benchmarks/online/damage_folds.csv)

No augmentation or additional encoder call. On an existing novelty alert with local severity above 1, compare the two smallest global cosine distances across different banks. The half rule sends the frame to defect review if the closest distance is less than half the runner-up distance. The anchored variant additionally requires at least 25% of the 32 × 32 local map values at or below the bank threshold. This is a familiarity proxy. Background can contribute, and a low score does not establish that a patch is intact. The alternate calibrated cutoff is the minimum second-to-third distance ratio of reserved normals, simulating removal of the first bank. These are exploratory alternatives on the same previously inspected test set.

| Rule | Known defects labeled unfamiliar (all banks) | Held-out products detected across folds | All-known accuracy |
|---|---:|---:|---:|
| Original | 44 | 1,725 / 1,725 | 91.83% |
| Half | 1 | 1,675 / 1,725 | 94.32% |
| Calibrated | 1 | 1,434 / 1,725 | 94.32% |
| Anchored | 22 | 1,715 / 1,725 | 93.10% |

The anchored rule recovers bottle/broken_large/003 (ratio 0.337, 40.1% below or at threshold). It sends seven unknown screws and three unknown capsules to defect review. The 43 defects originally passed as good are unchanged. All rules only reclassify rejected items. For an open product mix retain the novelty alert and annotate suspected damage until the production job or a reviewer confirms identity. No alerts are added to normal memory.

## Reproduce

Use the [GPU environment](../quality/README.md) and run the [mixed-stream experiment](stream.md) first. Start with an empty artifacts/quality/online when changing feature extraction or data. The compressed browser view needs the previous local gallery as input. The CSV results do not.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.gpu/bin/python -m quality.online_cache
.gpu/bin/python -m quality.online
.venv/bin/python -m quality.paired
.gpu/bin/python -m quality.novelty_check
.gpu/bin/python -m quality.damage
.gpu/bin/python -m quality.online_gallery artifacts/gallery.html artifacts/audit.html
.venv/bin/python -m pytest -q
```

The local Ukrainian gallery contains resized MVTec photos and annotation contours under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The toggle removes the selected product from both methods and retains the current image. Filters describe the all-known experiment. Each heatmap shows local severity in units of its own threshold, clipped to 2.55 and rounded for display only. Cyan outlines are manual annotations. Results use unrounded scores.
