"""Stage 4: score SUIM-Net predictions against the MUOT_3M ground-truth masks.

For every frame and every prediction variant this computes
  IoU   foreground IoU after thresholding the score map at --threshold
  MAE   mean absolute error of the continuous score map
  Fw    Margolin et al. weighted F-measure of the continuous score map
at SUIM-Net's output resolution (the ground-truth mask is resized to match,
as in the SUIM repo's get_f1_iou.py).

Prediction variants (MUOT_3M has one target per video and no SUIM class label):
  any   max over all five SUIM-Net object channels (class-agnostic foreground)
  RO, FV, HD, RI, WR   a single SUIM-Net channel

Outputs in WORK/results/<base>/:
  per_frame.csv, per_video.csv, summary.csv, summary.md, examples/*.png
"""
import argparse
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from common import SUIM_CLASSES, SUIM_CLASS_NAMES
from metrics import iou, mae, weighted_fmeasure


def variant_map(probs, variant):
    """probs: (H, W, 5) float in [0, 1] -> (H, W) score map for this variant."""
    if variant == "any":
        return probs.max(axis=-1)
    return probs[..., SUIM_CLASSES.index(variant)]


def load_gt(work, video, frame, h, w):
    m = cv2.imread(str(work / "gt_masks" / video / f"{frame:06d}.png"), cv2.IMREAD_GRAYSCALE)
    m = cv2.resize(m.astype(np.float32) / 255.0, (w, h), interpolation=cv2.INTER_AREA)
    return m >= 0.5


def eval_video(pred_path, work, variants, threshold, beta2, min_gt_score):
    video = pred_path.stem
    gt_info = work / "gt_masks" / f"{video}.csv"
    if not gt_info.exists():
        return []
    q = pd.read_csv(gt_info).set_index("frame")
    data = np.load(pred_path)
    rows = []
    for frame, p in zip(data["frames"], data["probs"]):
        frame = int(frame)
        if frame not in q.index or q.at[frame, "gt_score"] < min_gt_score:
            continue
        probs = p.astype(np.float32) / 255.0
        h, w = probs.shape[:2]
        gt = load_gt(work, video, frame, h, w)
        if not gt.any():                       # undefined for an empty target, as in SUIM
            continue
        for v in variants:
            s = variant_map(probs, v)
            pb = s > threshold
            fw, pw, rw = weighted_fmeasure(s, gt, beta2)
            rows.append(dict(video=video, frame=frame, variant=v,
                             iou=iou(pb, gt), iou_bg=iou(~pb, ~gt), mae=mae(s, gt),
                             fw=fw, pw=pw, rw=rw, gt_frac=float(gt.mean()),
                             pred_frac=float(pb.mean())))
    return rows


def summarize(df):
    g = df.groupby("variant")
    frame_level = g.agg(frames=("iou", "size"), mIoU=("iou", "mean"),
                        fw=("fw", "mean"), mae=("mae", "mean"))
    frame_level["mIoU_fg_bg"] = g.apply(lambda d: ((d.iou + d.iou_bg) / 2).mean())
    per_video = df.groupby(["variant", "video"])[["iou", "fw", "mae"]].mean()
    video_level = per_video.groupby("variant").mean().add_suffix("_video_avg")
    out = frame_level.join(video_level)
    out["videos"] = df.groupby("variant")["video"].nunique()
    order = ["any"] + [c for c in SUIM_CLASSES if c in out.index]
    return out.loc[[v for v in order if v in out.index]], per_video.reset_index()


def save_examples(df, work, base, out_dir, n=4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = df[df.variant == "any"].sort_values("iou")
    if d.empty:
        return
    picks = {"worst": d.head(n), "median": d.iloc[len(d) // 2 - n // 2: len(d) // 2 + n - n // 2],
             "best": d.tail(n)}
    out_dir.mkdir(parents=True, exist_ok=True)
    for label, sel in picks.items():
        fig, axes = plt.subplots(len(sel), 3, figsize=(10, 2.8 * len(sel)), squeeze=False)
        for ax, r in zip(axes, sel.itertuples()):
            data = np.load(work / "preds" / base / f"{r.video}.npz")
            k = int(np.where(data["frames"] == r.frame)[0][0])
            s = data["probs"][k].max(axis=-1) / 255.0
            h, w = s.shape
            img = cv2.cvtColor(cv2.imread(str(work / "frames" / r.video / f"{r.frame:06d}.jpg")),
                               cv2.COLOR_BGR2RGB)
            ax[0].imshow(cv2.resize(img, (w, h))); ax[0].set_title(f"{r.video} #{r.frame}", fontsize=8)
            ax[1].imshow(load_gt(work, r.video, r.frame, h, w), cmap="gray"); ax[1].set_title("GT mask", fontsize=8)
            ax[2].imshow(s, cmap="magma", vmin=0, vmax=1)
            ax[2].set_title(f"SUIM-Net any  IoU={r.iou:.2f} Fw={r.fw:.2f} MAE={r.mae:.3f}", fontsize=8)
            for a in ax:
                a.axis("off")
        fig.tight_layout()
        fig.savefig(out_dir / f"{label}.png", dpi=110)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", required=True)
    ap.add_argument("--base", default="VGG", choices=["VGG", "RSB"])
    ap.add_argument("--variants", default="any," + ",".join(SUIM_CLASSES))
    ap.add_argument("--threshold", type=float, default=0.5, help="binarization threshold for IoU")
    ap.add_argument("--beta2", type=float, default=1.0, help="beta^2 in the weighted F-measure")
    ap.add_argument("--min-gt-score", type=float, default=float("-inf"),
                    help="drop frames whose SAM pseudo-mask confidence is below this (e.g. 0.8)")
    ap.add_argument("--workers", type=int, default=0, help="0 = all CPUs Slurm gave you")
    args = ap.parse_args()

    work = Path(args.work)
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    pred_files = sorted((work / "preds" / args.base).glob("Video_*.npz"))
    pred_files = [p for p in pred_files if not p.name.endswith(".tmp.npz")]
    print(f"Scoring {len(pred_files)} videos, variants: {variants}")

    import os
    workers = args.workers or int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    fn = partial(eval_video, work=work, variants=variants, threshold=args.threshold,
                 beta2=args.beta2, min_gt_score=args.min_gt_score)
    rows = []
    with Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(fn, pred_files), 1):
            rows.extend(r)
            if i % 50 == 0:
                print(f"  {i}/{len(pred_files)} videos", flush=True)
    if not rows:
        raise SystemExit("No frames scored: check that stages 2 and 3 finished.")

    df = pd.DataFrame(rows)
    out_dir = work / "results" / args.base
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "per_frame.csv", index=False)
    summary, per_video = summarize(df)
    per_video.to_csv(out_dir / "per_video.csv", index=False)
    summary.to_csv(out_dir / "summary.csv")

    lines = [f"# SUIM-Net ({args.base}) on MUOT_3M",
             "",
             f"{df.video.nunique()} videos, {df[df.variant == variants[0]].shape[0]} frames. "
             f"IoU threshold {args.threshold}, Fw beta^2 = {args.beta2}.",
             "",
             "| Variant | Frames | mIoU (fg) | mIoU (fg+bg) | Fw | MAE | mIoU / Fw / MAE, video-avg |",
             "|---|---|---|---|---|---|---|"]
    for v, r in summary.iterrows():
        label = "any (max of 5)" if v == "any" else f"{v} ({SUIM_CLASS_NAMES[v]})"
        lines.append(f"| {label} | {int(r.frames)} | {r.mIoU:.3f} | {r.mIoU_fg_bg:.3f} | {r.fw:.3f} | "
                     f"{r.mae:.3f} | {r.iou_video_avg:.3f} / {r.fw_video_avg:.3f} / {r.mae_video_avg:.3f} |")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    save_examples(df, work, args.base, out_dir / "examples")
    print(f"\nResults written to {out_dir}")


if __name__ == "__main__":
    main()
