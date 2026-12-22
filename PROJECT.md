# Experiment contract

The current study asks how image rejection, region localization and CPU cost change across three approaches and three deployment precisions. The [report](paper/study.md) fixes the protocol. Use Python 3.12 on x86-64 Linux. Run [reproduce.sh](reproduce.sh) from a clean checkout. It installs the CPU wheels and builds the local artifacts. The source data and trained models are excluded from the current working tree.

## Add a category

After activating the environment, pass the same category name to each stage. Use a new output directory for changes to an existing experiment.

```bash
source .venv/bin/activate
python data/download.py cable
python train.py cable
python quantize.py cable
python evaluate.py cable
```

Check image counts, mask alignment and fit/calibration split before reporting another category. The demo, bootstrap and regression checks currently target bottle.

## Extend the comparison

Export a batch-one float32 input named `image` with shape 1 × 3 × 96 × 96 and a single finite map with shape 1 × 1 × H × W. Larger values indicate more anomalous patches. Register the graph in quantize.py and demo/app.py and adjust the expected benchmark set in tests. Evaluation discovers ONNX files automatically. Keep unrelated graphs outside the category folder.

The archive is indexed in [history](docs/history.md). Next experiments should rebuild the INT8 PatchCore bank, repeat over seeds, and measure memory and energy on a target device.
