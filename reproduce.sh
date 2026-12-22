#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then uv venv --python 3.12; fi
source .venv/bin/activate
uv pip install torch==2.7.1+cpu torchvision==0.22.1+cpu --extra-index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements.txt
python data/download.py
python train.py
python quantize.py
python rebuild.py bottle
python evaluate.py
python -m pytest -q
