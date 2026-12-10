#!/bin/bash
# Submit the whole SUIM-Net on MUOT_3M evaluation as a chain of Slurm jobs on the teach cluster.
#
#   bash run_pipeline.sh test     # 3 videos end to end, to check everything works (~15 min)
#   bash run_pipeline.sh          # full run on the chosen split
#
# Each stage waits for the previous one (afterok). Every stage skips work that
# is already done, so if something fails, fix it and run this script again.
set -euo pipefail

# ---------------- settings ----------------
DATA_ROOT="/ix1/cs1674-2026f/vic164/MUOT_3M"        # where the dataset was downloaded
WORK="/ix1/cs1674-2026f/vic164/suimnet_eval"        # frames, masks, predictions, results
SPLIT="test"            # test (909 videos) or train
STRIDE=30               # evaluate every 30th frame (~1 per second)
BASE="VGG"              # SUIM-Net variant: VGG (better) or RSB (faster)
GT_METHOD="sam"         # sam = SAM masks from the GT boxes; box = filled boxes
SAM_MODEL="facebook/sam-vit-huge"
CKPT_DIR="$HOME/suimnet_ckpt"
ENV_DIR="$HOME/envs"
ACCOUNT="cs1674-2026f"
SHARDS=8                # parallel array tasks per stage
MAX_VIDEOS=0            # 0 = all
# ------------------------------------------

if [ "${1:-}" = "test" ]; then
  WORK="${WORK}_test"; SHARDS=1; MAX_VIDEOS=3
  echo "TEST MODE: 3 videos -> $WORK"
fi

CODE="$(cd "$(dirname "$0")" && pwd)"
CKPT_FILE=$(find "$CKPT_DIR" -name "suimnet_$(echo $BASE | tr A-Z a-z)5.hdf5" | head -1)
[ -n "$CKPT_FILE" ] || { echo "No suimnet_*5.hdf5 for $BASE in $CKPT_DIR (run setup_envs.sh)"; exit 1; }
mkdir -p "$WORK/logs"

COMMON=(-M teach -A "$ACCOUNT" --parsable --chdir="$CODE" --export=ALL,NUM_SHARDS=$SHARDS)
LAST=$(( SHARDS - 1 ))
jid() { echo "${1%%;*}"; }   # sbatch -M prints "id;cluster"

j1=$(jid "$(sbatch "${COMMON[@]}" -J suim1_frames -p cpu -c 4 --mem=16G -t 12:00:00 \
  --array=0-$LAST -o "$WORK/logs/1_frames_%A_%a.log" \
  --wrap="$ENV_DIR/suim-tf/bin/python 01_extract_frames.py --data-root '$DATA_ROOT' --work '$WORK' \
          --split $SPLIT --stride $STRIDE --max-videos $MAX_VIDEOS")")
echo "stage 1 (extract frames):   job $j1"

j2=$(jid "$(sbatch "${COMMON[@]}" -J suim2_gt -p gpu --gres=gpu:1 -c 4 --mem=32G -t 12:00:00 \
  --array=0-$LAST -d afterok:$j1 -o "$WORK/logs/2_gt_%A_%a.log" \
  --wrap="HF_HOME='$WORK/.hf_cache' $ENV_DIR/suim-sam/bin/python 02_make_gt_masks.py --work '$WORK' \
          --method $GT_METHOD --sam-model $SAM_MODEL")")
echo "stage 2 (GT masks, $GT_METHOD):  job $j2"

j3=$(jid "$(sbatch "${COMMON[@]}" -J suim3_pred -p gpu --gres=gpu:1 -c 4 --mem=32G -t 12:00:00 \
  --array=0-$LAST -d afterok:$j1 -o "$WORK/logs/3_pred_%A_%a.log" \
  --wrap="$ENV_DIR/suim-tf/bin/python 03_run_suimnet.py --work '$WORK' --base $BASE --ckpt '$CKPT_FILE'")")
echo "stage 3 (SUIM-Net $BASE):    job $j3"

j4=$(jid "$(sbatch "${COMMON[@]}" -J suim4_eval -p cpu -c 16 --mem=32G -t 6:00:00 \
  -d afterok:$j2:$j3 -o "$WORK/logs/4_eval_%j.log" \
  --wrap="$ENV_DIR/suim-tf/bin/python 04_evaluate.py --work '$WORK' --base $BASE")")
echo "stage 4 (metrics):          job $j4"

echo
echo "Watch:   squeue -M teach -u \$USER"
echo "Logs:    $WORK/logs/"
echo "Results: $WORK/results/$BASE/summary.md"
