# Edge anomaly detection

[Українською](README.uk.md) · [Research paper](paper/study.md) · [Raw measurements](benchmarks/bottle) · [Earlier work](docs/history.md)

Can a small CPU model flag a damaged bottle and show where the damage is? This repository compares three ways of learning from defect-free images on **MVTec AD · bottle**. Each runs in ONNX Runtime with a 96 × 96 input.

| Input | Student–Teacher | EfficientAD variant | PatchCore variant |
|:---:|:---:|:---:|:---:|
| ![Chipped bottle rim](docs/input.png) | ![Student error](docs/student-teacher.png) | ![Combined error](docs/efficientad.png) | ![Nearest patch distance](docs/patchcore.png) |

FP32 inference on `broken_small/000.png`. Orange intensity is relative to each detector’s threshold. [Image source and license](#credits).

## What worked on a laptop CPU

| FP32 model | Image AUROC ↑ | Pixel AUROC ↑ | AUPRO ↑ | F1 ↑ | Median ms ↓ | MiB ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Student–Teacher | **0.988** | 0.872 | 0.600 | 0.976 | 27.36 | **11.01** |
| EfficientAD | 0.974 | 0.884 | 0.614 | 0.952 | 28.52 | 12.97 |
| PatchCore | 0.985 | **0.963** | **0.800** | **0.984** | **5.07** | 11.37 |

**Start with PatchCore FP16** for this CPU if storage matters. It occupied 5.69 MiB and made the same two errors as FP32. INT8 cut median latency to 4.63 ms but increased errors to 13. [Compare all nine exports](benchmarks/bottle/summary.csv).

One Ryzen 5 6600H, one inference thread, 83 test images. These are compact adaptations. Other categories, accelerators and production camera feeds remain untested.

## Run the demo

On Linux x86-64 with Git, curl and [uv](https://docs.astral.sh/uv/), run the following commands. The first run downloads the bottle split and checked pretrained backbones, trains on CPU, exports nine models, benchmarks them and runs the tests. Allow several minutes and a few GB of disk. Training replaces local results in `benchmarks/bottle`.

```bash
git clone --depth 1 https://github.com/LatkoNazar/edge-anomaly-detection.git
cd edge-anomaly-detection
./reproduce.sh
.venv/bin/python -m demo.app
```

Open [localhost:5050](http://127.0.0.1:5050). Choose a sample or upload a centered, top-down bottle image. Pick precision before submitting. Expand each predicted mask to see pixels above the image threshold. Repeat only the last command for later launches.

## Explore the experiment

- [Training](train.py) fits the [two distillation models](approaches/distillation.py) and selects a [PatchCore memory bank](approaches/patchcore.py).
- [Quantization](quantize.py) exports FP16 and static INT8 convolution variants. [Evaluation](evaluate.py) fits thresholds on held-out normals and writes per-image results.
- Run `.venv/bin/python benchmarks/uncertainty.py` for paired intervals or `.venv/bin/python preview.py` to regenerate the example.
- [Protocol and extension guide](PROJECT.md) · [Glossary](GLOSSARY.md) · [Migration map](docs/history.md)

## Credits

Original project code is [MIT licensed](LICENSE). The example and three heatmap adaptations use MVTec Software GmbH’s [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) via the [Voxel51 mirror](https://huggingface.co/datasets/Voxel51/mvtec-ad), under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Changes include resizing and anomaly overlays. Respect the noncommercial dataset terms. Third-party weights and historical contributions retain their own terms.
