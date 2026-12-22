# Edge anomaly detection

[**Open the inspection station**](https://latkonazar.github.io/edge-anomaly-detection/) · [Paper (PDF)](paper/inspection.pdf) · [Conveyor video](docs/inspection-line.mp4) · [Українською](README.uk.md)

Can a laptop spot a damaged part before it leaves the camera’s field of view? We tested three compact detectors across all **15 MVTec AD categories**, from bottle rims to screw threads. PatchCore was fast enough for the requested latency budget. The largest remaining problem was missed defects on small or textured products.

[![Conveyor replay with bottle inspection, pass and reject lanes](docs/line.jpg)](docs/inspection-line.mp4)

### Try it in a browser

Select a category and choose **INT8** or **FP32**. Click a sample, run a 12-item sequence, open your own photo or enable a webcam. Center the part and match the sample lighting. Each frame stays on your device. The orange box marks high-scoring patches. The label is the dataset reference, independent of the model decision.

The [30-second video](docs/inspection-line.mp4) replays actual native INT8 decisions for bottles, metal nuts and hazelnuts. Belt speed is illustrative. The live app runs fresh PatchCore inference in WebAssembly with a bank calibrated for that runtime.

### What the experiment found

| Native model | Image AUROC | Pixel AUROC | F1 | CPU median |
|---|---:|---:|---:|---:|
| Student–Teacher FP32 | 0.827 | 0.864 | 0.655 | 29.19 ms |
| EfficientAD variant FP32 | 0.786 | 0.848 | 0.594 | 30.63 ms |
| PatchCore FP32 | **0.855** | **0.913** | 0.751 | 5.59 ms |
| PatchCore INT8, original bank | 0.836 | 0.846 | 0.665 | **5.23 ms** |
| PatchCore INT8, rebuilt bank | 0.834 | 0.901 | **0.756** | 5.26 ms |

Metrics average categories equally. Latency pools 1,725 images per model on a Ryzen 5 6600H. [All precisions](benchmarks/overall.csv) · [Per-category errors](benchmarks/categories.csv) · [GPU timings](benchmarks/gpu.csv) · [Browser measurements](benchmarks/browser.json)

**Limits.** Rebuilt INT8 reached 71.5% pooled binary accuracy. It missed 109 defective screws and one defective bottle. The 95% accuracy and 2× speedup targets remain unmet. The model requires a known product category and does not name the defect. A synthetic 30 FPS source verified the webcam path. Physical cameras, embedded boards and factory lighting remain untested.

### Reproduce

Run the [full protocol](PROJECT.md) to train, quantize, evaluate and rebuild the web app. For a quick local copy of the published demo, use Git and Python 3 without training.

```bash
git clone --depth 1 --branch gh-pages https://github.com/LatkoNazar/edge-anomaly-detection.git inspection-site
python3 -m http.server 5050 --bind 127.0.0.1 --directory inspection-site
```

Open [localhost:5050](http://127.0.0.1:5050). [Glossary](GLOSSARY.md) · [Migration map](docs/history.md) · [Original bottle pilot](paper/study.md)

### Credits

Original project code uses the [MIT license](LICENSE). Resized samples, overlays and the conveyor replay use [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) from MVTec Software GmbH via the [Voxel51 mirror](https://huggingface.co/datasets/Voxel51/mvtec-ad) under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Respect the noncommercial dataset terms. Third-party weights, runtime libraries and earlier contributions retain their own terms.
