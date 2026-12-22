# Acceptance checks against the inspection brief

These measurements refer to the 96 px pilot. See the [updated study](../paper/quality.pdf) for 256 px models and the separate 560 px GPU reference.

| Check | Measurement | Outcome |
|---|---|---|
| CPU latency below 200 ms | Rebuilt PatchCore INT8, p50 5.26 ms, p95 7.58 ms, maximum 24.13 ms | Met in this run |
| Laptop GPU below 100 ms | RTX 3050 Laptop FP32, p50 1.26 ms, p95 1.45 ms, maximum 2.26 ms | Met in this run |
| INT8 under 15 MB | 3.65 MB per native PatchCore graph including the reference bank | Met |
| Over 2× faster and 4× smaller | 1.06× ratio of median latencies and 3.27× size ratio relative to FP32 | Unmet |
| Over 95% accuracy | Rebuilt INT8 classified 71.5% of the 1,725 test images correctly | Unmet |
| Multiclass defect identification | Known product category and binary pass/reject decision. Reference labels are displayed only for samples | Outside this detector |
| 30 FPS live feed | Synthetic 640 × 480 feed at 30 FPS sustained about 30 processed frames/s over five seconds | Physical camera unverified |
| Overlay, model selection and capture | High-score box, distance and threshold, measured inference time, processed FPS, snapshot and FP32/INT8 selector | Implemented |
| Resource monitoring and industrial robustness | No live GPU/CPU telemetry, production triggers or controlled lighting sweep | Unverified |

The reference bank is calibrated for its runtime. Distances are not calibrated defect probabilities. The browser tests compare against the respective reference decision for each backend. They do not imply perfect prediction accuracy.

## Moving to another device

Start with the CPU provider and the same RGB crop, channel statistics, 96 × 96 input and batch size one. Record the camera timestamp before preprocessing. Use a one-frame queue to avoid inspecting stale products. On Jetson, validate supported ONNX operators and precision on the target runtime. On Raspberry Pi, measure memory, sustained frame rate and thermal throttling with a single category loaded. Recompute nominal embeddings, thresholds and test results when kernels change. Repeat latency measurements with capture, transfer, preprocessing and actuation included. No board measurements have been made.
