# Reproducing the inspection experiments

For the 256 px browser models and DINOv2 GPU experiments, see [the second study](quality/README.md). The steps below reproduce the 96 px baseline.

[Report](paper/inspection.pdf) · [Demo](https://latkonazar.github.io/edge-anomaly-detection/) · [Acceptance checks](docs/acceptance.md)

Use a clean checkout on Linux x86-64 with curl, Git, uv, Node 24 and npm. Allow room for the full dataset, runtime and 150 ONNX exports. Download requests can be throttled. Rerunning reuses completed images. The commands rewrite local benchmark files.

## Reference environment

```bash
git clone --depth 1 https://github.com/LatkoNazar/edge-anomaly-detection.git
cd edge-anomaly-detection
uv venv --python 3.12
source .venv/bin/activate
uv pip install torch==2.7.1+cpu torchvision==0.22.1+cpu --extra-index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements.txt
npm install --prefix web
./all.sh
python -m demo.app
```

The default trains everything on CPU. For the recorded training configuration, replace the all.sh line with these commands on a CUDA-capable machine. The original bottle pilot ran on CPU. The other 14 categories used the CUDA environment. Different runtime versions and GPU reductions may change the fitted weights.

```bash
uv venv --python 3.12 .gpu
uv pip install --python .gpu/bin/python torch==2.6.0+cu124 torchvision==0.21.0+cu124 --extra-index-url https://download.pytorch.org/whl/cu124
uv pip install --python .gpu/bin/python onnx==1.24.0 pillow==13.0.0 numpy==2.5.5
TRAIN_PYTHON=.gpu/bin/python ./all.sh --cuda
.gpu/bin/python gpu_check.py
```

Open [the station](http://127.0.0.1:5050/) or [the three-model bottle comparison](http://127.0.0.1:5050/compare). For a bottle-only training check use ./reproduce.sh. Without the static build the root serves the bottle comparison.

## Data and outputs

1. data/download.py reconstructs the official split from a pinned Voxel51 snapshot. shared/images.py holds out every fifth sorted training image for threshold calibration.
2. train.py trains both students and selects a PatchCore memory per category. quantize.py exports FP16 and INT8. rebuild.py reselects 256 memory vectors from quantized features. The random projection uses a separate NumPy seed-42 generator.
3. sweep.py uses three single-thread ONNX CPU workers. benchmark_report.py computes equal-category metrics and pooled timing. The web row in overall.csv times only the WASM encoder under Node. The browser measurements below cover the complete session.
4. wasm.py runs the same fit and calibration splits through ONNX Runtime Web, then evaluates distances with NumPy. web/build.py moves the memory to external inputs so all FP32 categories share one graph. The gh-pages branch contains the static build and sample subsets. No user images leave the browser.
5. Test labels are used for evaluation only. For new experiments, avoid tuning thresholds to these published test results. Preserve historical measurements separately.

## Verify the browser and render artifacts

Run the station in another shell. Set CHROME to a local Chromium executable. The test uses a synthetic camera, checks all 360 sample/precision combinations and runs the sorting sequence at a mobile viewport.

```bash
ffmpeg -f lavfi -i testsrc2=size=640x480:rate=30 -t 2 -pix_fmt yuv420p artifacts/camera.y4m
CAMERA="$(realpath artifacts/camera.y4m)" node web/test.cjs http://127.0.0.1:5050/ benchmarks/browser.json
python web/compare.py
uv pip install reportlab==5.2.0
python paper/render.py
python video/prepare.py
npm install --prefix video
(cd video && npx remotion render index.jsx Inspection ../artifacts/render.mp4 --concurrency=4 --crf=22 --x264-preset=veryfast)
ffmpeg -y -i artifacts/render.mp4 -c copy -movflags +faststart docs/inspection-line.mp4
ffmpeg -y -ss 3.95 -i docs/inspection-line.mp4 -frames:v 1 -q:v 2 docs/line.jpg
ffmpeg -y -i docs/inspection-line.mp4 -vf 'fps=15,scale=960:-2:flags=lanczos' -c:v libwebp_anim -quality 72 -loop 0 -an docs/conveyor.webp
python -m web.build artifacts/site web/node_modules
```

The PDF renderer uses DejaVu Sans fonts from the standard Linux path. The video replays the first four normals and four round-robin defective examples for each of three categories. Each prediction and GPU time comes from [Dual Live](benchmarks/edge/live.csv). The last three seconds compare completed updates from the [virtual camera trials](benchmarks/edge/live_video.csv). The MP4 runs at 60 FPS. Both READMEs use the original MP4 as a GitHub video attachment. The optional WebP preview runs at 15 FPS. The scanner position and playback speed are illustrative. A mismatched reference and decision is a real error.
