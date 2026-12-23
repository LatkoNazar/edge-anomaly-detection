# Inspection during a product change

[Separate pilot with measured Gemini Decision 2 responses](decisions.md)

[Scenario table](../benchmarks/return_line/trials.csv) · [Individual novelty alerts](../benchmarks/return_line/examples.csv) · [DINOv2 evidence](online.md)

![Inspection station with a return loop and separate quarantine](../docs/return-line.svg)

The production question is whether a line can continue sorting familiar items while a previously unseen product awaits approval. A single version change per run isolates the effect of buffer capacity and update latency. The upper loop carries physical items back to the inlet. Dashed arrows represent data and bank publication. The two production exits are pass and reject. Unresolved items go into a separate hold area.

## Proposed control logic

1. Track each item with an ID, capture timestamp, bank version, score record and return count. Use a carrier ID or synchronized encoder tracking at the merge. A new image of the same item must never count as another independent reference.
2. On a novelty alert, hold the item and send the image, nearest references, anomaly map and available production specification to an asynchronous review service. A vision-language model can propose identity, visible damage, or abstention. A damaged first arrival must remain outside the normal reference set.
3. For a suspected new product, check the proposed identity against the production job. Collect separately verified normal examples from distinct items. Build a candidate bank and calibrate on disjoint normals. Evaluate known products and held-out defects against the candidate, then atomically publish a version or retain the previous one. If no reliable reference is available, keep the candidate out of service.
4. Release waiting items in arrival order for one return inspection under a newer version. Route an unresolved result, an expired wait or a full buffer to isolation. In an implementation, loss of tracking or a full isolation area should trigger a controlled hold. The replay assumes unlimited isolation capacity.

## What the simulation measures

The simulator uses the saved [paired DINOv2 decisions](../benchmarks/online/predictions.csv) from 14 and 15 enrolled categories, with the same 560 px preprocessing and RTX 3050 Laptop GPU reference as the original study. It runs on CPU without new inference. A scheduled production change starts at item 101, after 100 familiar arrivals. That first new item is deliberately defective. Ground truth only defines the stress scenario and evaluates outcomes. It does not train the bank. In mixed runs we shuffle the rest immediately. In burst runs the first 32 items after the change all come from the new category.

The activation clock starts at the scheduled change. A complete independently built bank becomes available after 0, 2, 6 or 12 seconds, or never. The run does not simulate a VLM producing labels, a bank being trained from buffered items, or the accuracy of the approval process. A changed version allows one retry of any pending alert, including a false novelty alert on a known product. A new alert after activation goes straight to isolation because no further update is scheduled.

We assume an intake of five items per second, alternating 100 ms intake and return slots on one station. Each return slot consumes capacity. No decision time is added beyond slot scheduling. The eight-second deadline is checked before service. The simulator reuses the original image and ignores camera pose changes, mechanical travel, collisions and actuator timing. A future pilot should measure these, the VLM error and delay distributions, tracking failures, and the time to obtain trusted examples.

## Replay results

15 product changes × 3 shuffles (42–44) × 2 arrival modes × 5 delay states × 4 capacities = 1,800 runs. Each reuses 1,725 test photos. Entries below are means per run over 45 product/order combinations. Peak is the largest observed occupancy. Quarantine includes timeouts, overflow and unresolved alerts. It is excluded from the count of correct automated decisions.

| Feed | Delay | Places | Peak | Returns | Overflow | Quarantine |
|---|---:|---:|---:|---:|---:|---:|
| Mixed | 6 s | 16 | 8 | 4.53 | 0 | 43.91 |
| Burst | 2 s | 16 | 12 | 10.89 | 0 | 43.91 |
| Burst | 6 s | 16 | 16 | 15.98 | 14.22 | 57.80 |
| Burst | 6 s | 32 | 31 | 30.20 | 0 | 43.91 |
| Burst | 6 s | 64 | 31 | 30.20 | 0 | 43.91 |
| Burst | 12 s | 16 | 16 | 1.96 | 16.62 | 75.09 |
| Burst | Offline | 16 | 16 | 0 | 16.62 | 154.73 |

At five arrivals per second a six-second burst can put 30 new items into the queue before publication. Earlier false novelty alerts can also occupy slots. A 32-place buffer was sufficient in these six-second trials. It is not a general sizing guarantee.

**The first item matters.** In the 45 six-second burst runs with 32 places, 43 first arrivals were correctly rejected, one was isolated and one defective pill (color/000) passed. Across 1,359 repeated inspections, 25 defective items passed. The loop resolves missing-reference decisions but cannot correct every detector error. In the offline scenario all unseen items were isolated.

## Reproduction

Run `.venv/bin/python -m quality.return_line` from the root with the committed decisions. Open `artifacts/return-line.html` locally to change product, order, arrival pattern, buffer size and delay. Run `.venv/bin/python -m pytest -q` for queue invariants and audit checks. The examples file records all initial novelty alerts in burst mode, seed 42, six seconds and 16 places. Times are ticks of 100 ms.
