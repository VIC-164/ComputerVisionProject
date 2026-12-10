#!/bin/bash
#SBATCH --job-name=suim0_train
#SBATCH --clusters=teach
#SBATCH --account=cs1674-2026f
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=suim0_train_%j.log
#
# Train SUIM-Net on the SUIM dataset and save it where run_pipeline.sh looks for it.
#
#   bash train_suimnet.sh quick     # 2 short epochs (~5 min) to check that it works
#   sbatch train_suimnet.sh         # full training run
set -euo pipefail
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1

SUIM_DIR="/ix1/cs1674-2026f/vic164/SUIM"     # dataset goes here (~175 MB)
CKPT_DIR="$HOME/suimnet_ckpt"
ENV_DIR="$HOME/envs"
BASE="VGG"
EPOCHS=50
STEPS=500                                     # authors used 5000 (about 10x longer)

if [ "${1:-}" = "quick" ]; then
  EPOCHS=2; STEPS=20; CKPT_DIR="${CKPT_DIR}_quicktest"
  echo "QUICK TEST: checkpoint -> $CKPT_DIR (not used by the pipeline)"
fi

# Download SUIM (mirror of the authors' release on Hugging Face) if needed
if [ ! -d "$SUIM_DIR/train_val" ]; then
  mkdir -p "$SUIM_DIR"
  echo "Downloading SUIM dataset ..."
  curl -L --fail -o "$SUIM_DIR/SUIM.zip" \
    "https://huggingface.co/datasets/SatwikKambham/suim/resolve/main/SUIM.zip"
  unzip -q -o "$SUIM_DIR/SUIM.zip" -d "$SUIM_DIR/unzipped"
  # move the folder that contains train_val/ and TEST/ up to SUIM_DIR
  top=$(dirname "$(find "$SUIM_DIR/unzipped" -type d -name train_val | head -1)")
  mv "$top"/* "$SUIM_DIR"/ && rm -rf "$SUIM_DIR/unzipped" "$SUIM_DIR/SUIM.zip"
fi
echo "SUIM: $(ls "$SUIM_DIR/train_val/images" | wc -l) train_val images, $(ls "$SUIM_DIR/TEST/images" 2>/dev/null | wc -l) test images"

cd "$(dirname "$(readlink -f "$0")")" 2>/dev/null || true
[ -f 00_train_suimnet.py ] || cd "${SLURM_SUBMIT_DIR:-.}"
"$ENV_DIR/suim-tf/bin/python" 00_train_suimnet.py --suim-root "$SUIM_DIR" --ckpt-dir "$CKPT_DIR" \
  --base "$BASE" --epochs "$EPOCHS" --steps-per-epoch "$STEPS"
