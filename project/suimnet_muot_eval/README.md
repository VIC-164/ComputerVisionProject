# SUIM-Net on MUOT_3M: segmentation benchmark pipeline

This pipeline evaluates pretrained SUIM-Net (Islam et al., IROS 2020) on MUOT_3M frames. It reports three metrics:

- **mIoU:** mean intersection over union.
- **Fw:** the weighted F-measure.
- **MAE:** mean absolute error.

## Stages

| # | Script | Runs on | What it does |
|---|---|---|---|
| 1 | `01_extract_frames.py` | CPU | Saves every Nth frame (default 30) where the target is visible, plus its box. |
| 2 | `02_make_gt_masks.py` | GPU | Turns each ground-truth box into a pixel mask using SAM prompted with the box. |
| 3 | `03_run_suimnet.py` | GPU | Runs SUIM-Net (VGG or RSB) and saves the 5 class score maps. |
| 4 | `04_evaluate.py` | CPU | Computes IoU, Fw and MAE per frame, then per video, then overall. |

`run_pipeline.sh` submits all four stages to the teach cluster as Slurm jobs, each waiting for the one before it. Every stage skips work that's already done, so if something fails you can just rerun the script.

## Quick start

```bash
bash setup_envs.sh            # one time: Python envs + SUIM-Net checkpoints
bash run_pipeline.sh test     # 3 videos, check that everything works
bash run_pipeline.sh          # full test split
cat /ix1/cs1674-2026f/vic164/suimnet_eval/results/VGG/summary.md
```

## Methodology choices (state these in your write-up)

- **Ground truth.** The MUOT_3M download comes with bounding boxes, not pixel masks. Stage 2 makes pseudo-masks by prompting SAM with each ground-truth box, which is how the MUOT_3M authors produced their masks. Each mask is clipped to its box, expanded by 10% on each side.
  - `--method box` uses the filled box itself as the mask instead.
  - `--min-gt-score 0.8` in stage 4 drops frames where SAM wasn't confident in its mask.
- **Class mapping.** SUIM-Net outputs 5 object maps, one each for RO, FV, HD, RI and WR. MUOT_3M marks a single target per video and gives it no SUIM class.
  - The headline variant, `any`, takes the per-pixel maximum over all 5 maps, which makes it a class-agnostic foreground score.
  - Each channel is also scored on its own. For example, FV alone suits fish targets.
  - SUIM-Net also segments objects that aren't the target, such as reefs and other fish. Under MUOT_3M's single-target labels these all count as false positives.
- **Resolution.** Metrics are computed at SUIM-Net's output size: 320×256 for VGG, 320×240 for RSB. The ground-truth mask is resized to match, as in the SUIM repo's `get_f1_iou.py`.
- **Metrics:**
  - **IoU:** the score map is thresholded at 0.5. `mIoU (fg)` is foreground IoU averaged over frames, following the SUIM paper. `mIoU (fg+bg)` averages the foreground and background IoU.
  - **Fw:** follows Margolin et al. (CVPR 2014): Fw = (1+β²)·Pw·Rw / (β²·Pw + Rw), with β² = 1 by default (change it with `--beta2`). It's computed on the continuous score map. The implementation matches PySODMetrics exactly.
  - **MAE:** the mean of |score − GT| over all pixels.
- **Excluded frames.** Frames where the target is absent are skipped, because IoU and Fw aren't defined for an empty ground truth. The SUIM evaluation does the same.
- **Averaging.** Results are reported two ways. Frame-averaged results weight long videos more; video-averaged results count every video equally.

## Outputs (`WORK/results/<base>/`)

- `summary.md` / `summary.csv`: the headline table.
- `per_video.csv`, `per_frame.csv`: for finding failure cases.
- `examples/{best,median,worst}.png`: each image shows the frame, the ground-truth mask and the SUIM-Net score map side by side.
