#!/bin/bash
# One-time setup: two Python environments (TensorFlow for SUIM-Net, PyTorch for SAM)
# plus the pretrained SUIM-Net checkpoints. Run from the JupyterHub terminal:
#     bash setup_envs.sh
# They are kept separate because TF and PyTorch each ship their own CUDA libraries.
set -euo pipefail

ENV_DIR="${ENV_DIR:-$HOME/envs}"
CKPT_DIR="${CKPT_DIR:-$HOME/suimnet_ckpt}"
PY="${PY:-python}"

ver=$($PY -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')
case "$ver" in
  3.9|3.10|3.11) echo "Using $PY (Python $ver)";;
  *) echo "TensorFlow 2.15 needs Python 3.9-3.11, but $PY is $ver."
     echo "Run this from the JupyterHub terminal, or set PY=/path/to/python3.11"; exit 1;;
esac

mkdir -p "$ENV_DIR"

echo "== TensorFlow env for SUIM-Net =="
$PY -m venv "$ENV_DIR/suim-tf"
"$ENV_DIR/suim-tf/bin/pip" install --quiet --upgrade pip
"$ENV_DIR/suim-tf/bin/pip" install --quiet "tensorflow[and-cuda]==2.15.1" "numpy<2" \
    pandas scipy pillow opencv-python-headless matplotlib gdown

echo "== PyTorch env for SAM ground-truth masks =="
$PY -m venv "$ENV_DIR/suim-sam"
"$ENV_DIR/suim-sam/bin/pip" install --quiet --upgrade pip
"$ENV_DIR/suim-sam/bin/pip" install --quiet "torch==2.5.1" "transformers==4.46.3" "numpy<2" \
    pandas pillow opencv-python-headless

echo "== SUIM-Net pretrained checkpoints =="
mkdir -p "$CKPT_DIR"
if ! find "$CKPT_DIR" -name "suimnet_*5.hdf5" | grep -q .; then
  "$ENV_DIR/suim-tf/bin/gdown" --folder \
    "https://drive.google.com/drive/folders/1aoluekvB_CzoaqGhLutwtJptIOBasl7i" -O "$CKPT_DIR" || {
    echo "gdown failed. Download suimnet_vgg5.hdf5 (and/or suimnet_rsb5.hdf5) from the link in"
    echo "the SUIM repo's ckpt/README.md and upload it to $CKPT_DIR"; }
fi
find "$CKPT_DIR" -name "*.hdf5"

echo "== Self-test =="
cd "$(dirname "$0")"
"$ENV_DIR/suim-tf/bin/python" metrics.py
"$ENV_DIR/suim-tf/bin/python" -c "
from suimnet_tf2 import build_suimnet
for b in ('VGG', 'RSB'):
    m = build_suimnet(b); print(b, 'SUIM-Net builds, output', m.output_shape)"
echo "Setup complete."
