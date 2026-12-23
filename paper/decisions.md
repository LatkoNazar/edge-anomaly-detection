# Should a novelty alert trigger adaptation?

[89 paired decisions](../benchmarks/decisions/pilot.csv) · [Inspection loop](return-line.md) · [Exact questions and routing logic](../quality/vlm.py)

**Recommendation.** Use the vision model to keep likely damage out of candidate memory. The enrollment controller owns the active bank version. A different-looking object may be defective, and a visually clean object may violate an unseen specification.

## Pilot

[Gemini Decision 2](https://openrouter.ai/google/gemini-decision-2) served as google/gemini-decision-2-20261215 through the [OpenRouter Decisions API](https://openrouter.ai/docs/guides/features/decisions). Each request included two normal photos from the nearest DINOv2 bank (training images 001 and 002), followed by one candidate. The benchmark maps bank IDs to names offline to fetch photos. Only JPEG pixels and fixed instructions were sent. The model did not receive paths, product names, annotations, heatmaps or previous decisions. Images were resized to 512 × 512 RGB with Lanczos, JPEG quality 94. Hardware for local preprocessing was a Ryzen 5 6600H. Remote accelerator details are unknown.

We included all 44 false novelty alerts from the all-known DINOv2 run. With Python random seed 42 we added one good and one defective held-out image per product plus one familiar good control per product. These 89 comparisons include 87 unique query photos. A control tests the reviewer in isolation, outside the normal routing policy. The pilot is deliberately enriched for failures and cannot estimate production prevalence or guarantee defect-free enrollment.

| Ground truth | Type correct | Damage flagged | No visible damage | Uncertain condition |
|---|---:|---:|---:|---:|
| Known defect misrouted as novel | 41/44 | 44 | 0 | 0 |
| Unseen good | 15/15 | 3 | 12 | 0 |
| Unseen defective | 15/15 | 14 | 0 | 1 |
| Known good control | 15/15 | 3 | 12 | 0 |

The known broken bottle (broken_large/003) was judged the same family and damaged. An unfamiliar oil-stained tile was judged different with uncertain condition. Three known defects (two transistors and one pill) were called different, yet the independent damage answer prevented enrollment. The policy isolated six good examples incorrectly. Twelve proposals were generated, all from held-out good items. This is only twelve observations. Model probabilities have not been calibrated on this task.

The API reported USD 0.0312568 total. Median HTTP time was 1.330 s, nearest-rank p95 1.758 s with up to four concurrent requests. This excludes input encoding, queueing, reference collection, bank construction, approval and physical return.

## Proposed controller

1. Continue the local detector for routine acceptance and rejection. On novelty, hold the carrier with a unique physical ID, evidence and current bank version. Coalesce duplicate frames and review one independent example at a time per candidate group.
2. Ask two independent choice questions in one call. Any visible damage routes to isolation even when identity is unknown. Record the identity hypothesis separately. A different, apparently clean product enters staging only. All other combinations, timeouts and invalid responses require review. No VLM answer can pass a part or write to normal memory.
3. Confirm a product change through the job manifest or independent inspection. Collect distinct approved normals, reserving separate calibration samples. A rejected first arrival can trigger investigation of a new family but contributes no reference patches. Without trustworthy examples, leave the candidate pending.
4. Build a versioned candidate memory without changing the encoder. Check held-out normal and defective parts against the line's acceptance criteria and retest existing categories. Promote only after validation. Reinspect queued parts once. Keep ambiguous cases isolated. Retain the previous bank for rollback.

Only steps 1 and 2 have paired predictions here. No reference was promoted. Online queue integration and the performance of a bank built from model-selected references remain untested. A slow-path call cannot catch a defect already passed by the local detector.

## Reproduction

The existing CSV and tests run offline. With the licensed local MVTec AD images and a securely configured OPENROUTER_API_KEY, the first command below makes billable external requests, up to 89 when starting from an empty artifacts/decisions directory. Use a fresh cache after changing the corpus, questions, selection order or model. Exporting a rerun replaces the local pilot CSV. The optional local gallery includes resized [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) images governed by [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

```bash
.venv/bin/python -m quality.vlm --send 89
.venv/bin/python -m quality.vlm --export
.venv/bin/python -m quality.decision_gallery
```
