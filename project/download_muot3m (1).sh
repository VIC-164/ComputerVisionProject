#!/bin/bash
#SBATCH --job-name=muot3m_dl
#SBATCH --clusters=teach            # change to smp/htc if your class account lives elsewhere
#SBATCH --partition=cpu
#SBATCH --account=cs1674-2026f         # your class Slurm account (same one you use in JupyterHub)
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=24:00:00             # resumable: if it times out, just resubmit
#SBATCH --output=muot3m_dl_%j.log

# ---------------------------------------------------------------------------
# Download MUOT_3M (AhsanBB/MUOT_3M-A_3_Million_Frame_Underwater_Object_Tracking_Dataset)
# from Hugging Face into your class storage on Pitt CRC.
#
# Usage:
#   Test run (2 videos only):   bash download_muot3m.sh test
#   Full run as a batch job:    sbatch download_muot3m.sh
# Re-running is safe: files already downloaded are skipped.
# ---------------------------------------------------------------------------

set -euo pipefail

# EDIT THIS: your class directory on /ix (run `crc-quota` to see it)
DATA_ROOT="/ix1/cs1674-2026f/vic164/MUOT_3M"

REPO="AhsanBB/MUOT_3M-A_3_Million_Frame_Underwater_Object_Tracking_Dataset"
MODE="${1:-full}"

mkdir -p "$DATA_ROOT"
# Keep the HF cache on big storage, not your 75 GB home directory
export HF_HOME="${DATA_ROOT}/.hf_cache"
export HF_HUB_ENABLE_HF_TRANSFER=1
python -m pip install --user --quiet --upgrade "huggingface_hub[cli]" hf_transfer "brotli>=1.2"

echo "Downloading to $DATA_ROOT (mode: $MODE)"
df -h "$DATA_ROOT" || true

$HOME/envs/hfdl/bin/python - "$REPO" "$DATA_ROOT" "$MODE" <<'EOF'
import sys
from huggingface_hub import snapshot_download

repo, dest, mode = sys.argv[1:4]
allow = None
if mode == "test":
    allow = ["README.md", "train/Video_0001/*", "train/Video_0002/*"]

snapshot_download(
    repo_id=repo,
    repo_type="dataset",
    local_dir=dest,
    allow_patterns=allow,
    max_workers=8,
)
print("Done.")
EOF

echo "Videos on disk:"
find "$DATA_ROOT/train" "$DATA_ROOT/test" -name "*.mp4" 2>/dev/null | wc -l
du -sh "$DATA_ROOT"
