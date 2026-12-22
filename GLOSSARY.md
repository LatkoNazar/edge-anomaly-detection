# Reading the benchmark

| Field | Interpretation |
|---|---|
| image_auc | Probability a random defective image outranks a random normal image, with half credit for ties |
| pixel_auc | Same comparison over all resized foreground and background pixels |
| aupro | Region-weighted overlap integrated up to 30% background false-positive rate and divided by 0.30 |
| f1 | Harmonic mean of defect precision and recall at the locked threshold |
| threshold | 95th percentile of the 42 validation maxima |
| p50_ms, p95_ms | Median and 95th percentile of measured CPU inference and map resizing |
| fps | Reciprocal of mean time per image in seconds |
| size_mib | ONNX bytes divided by 1,048,576 |
| peak_rss_mib | Maximum resident memory of the evaluator process in MiB |
| QDQ | Quantize and dequantize operators around selected graph operations |
| Coreset | Representative subset of nominal patch features used for nearest-neighbor search |

## Full study

Accuracy is the fraction of correct binary decisions. Macro metrics average the 15 categories equally. Pooled accuracy counts each test image once. The original INT8 graph retains the FP32 memory. Rebuilt INT8 uses memory selected with the quantized encoder. Web uses a separately fitted WebAssembly bank. Its overall.csv timing measures encoder execution only. browser.json records full ONNX session calls.
