"""Stage 2: build pixel-level ground-truth masks for the sampled frames.

MUOT_3M ships bounding boxes, not pixel masks, so we derive masks from the boxes:
  --method sam  prompt Segment Anything with the ground-truth box (default;
                the same approach the MUOT_3M authors used for their masks)
  --method box  fill the box itself (coarse, but no model needed)

Writes WORK/gt_masks/<video>/<frame:06d>.png (0/255) and WORK/gt_masks/<video>.csv
with per-frame quality info. Safe to re-run.
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from common import shard


def box_mask(h, w, x, y, bw, bh):
    m = np.zeros((h, w), np.uint8)
    x0, y0 = max(0, int(round(x))), max(0, int(round(y)))
    x1, y1 = min(w, int(round(x + bw))), min(h, int(round(y + bh)))
    m[y0:y1, x0:x1] = 1
    return m


class SamMasker:
    def __init__(self, model_name, device):
        import torch
        from transformers import SamModel, SamProcessor
        self.torch = torch
        self.device = device
        self.processor = SamProcessor.from_pretrained(model_name)
        self.model = SamModel.from_pretrained(model_name).to(device).eval()

    def __call__(self, images_rgb, boxes_xyxy):
        inputs = self.processor(images=images_rgb,
                                input_boxes=[[b] for b in boxes_xyxy],
                                return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.model(**inputs, multimask_output=False)
        masks = self.processor.image_processor.post_process_masks(
            out.pred_masks.cpu(), inputs["original_sizes"].cpu(), inputs["reshaped_input_sizes"].cpu())
        scores = out.iou_scores.cpu().numpy().reshape(len(images_rgb))
        return [m[0, 0].numpy().astype(np.uint8) for m in masks], scores


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", required=True)
    ap.add_argument("--method", default="sam", choices=["sam", "box"])
    ap.add_argument("--sam-model", default="facebook/sam-vit-huge",
                    help="any Hugging Face SAM checkpoint, e.g. facebook/sam-vit-base for speed")
    ap.add_argument("--batch-size", type=int, default=2,
                    help="frames per SAM forward pass; 2 fits sam-vit-huge on an 8 GB GPU")
    ap.add_argument("--box-margin", type=float, default=0.10,
                    help="SAM mask is clipped to the box grown by this fraction (removes spill); -1 disables")
    args = ap.parse_args()

    work = Path(args.work)
    index_files = shard(sorted((work / "index").glob("Video_*.csv")))
    print(f"{len(index_files)} videos in this shard, method={args.method}")

    masker = None
    if args.method == "sam":
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print("SAM device:", device)
        masker = SamMasker(args.sam_model, device)

    for idx_path in index_files:
        name = idx_path.stem
        done_marker = work / "gt_masks" / f"{name}.csv"
        if done_marker.exists():
            print(name, "skipped")
            continue
        out_dir = work / "gt_masks" / name
        out_dir.mkdir(parents=True, exist_ok=True)
        df = pd.read_csv(idx_path)
        rows = []
        for start in range(0, len(df), args.batch_size):
            chunk = df.iloc[start:start + args.batch_size]
            imgs = [cv2.cvtColor(cv2.imread(str(work / "frames" / name / f"{int(r.frame):06d}.jpg")),
                                 cv2.COLOR_BGR2RGB) for r in chunk.itertuples()]
            bmasks = [box_mask(im.shape[0], im.shape[1], r.x, r.y, r.w, r.h)
                      for im, r in zip(imgs, chunk.itertuples())]
            if masker is None:
                masks, scores = bmasks, np.ones(len(imgs))
            else:
                xyxy = [[r.x, r.y, r.x + r.w, r.y + r.h] for r in chunk.itertuples()]
                masks, scores = masker(imgs, xyxy)
                if args.box_margin >= 0:
                    clipped = []
                    for im, r, m in zip(imgs, chunk.itertuples(), masks):
                        mx, my = r.w * args.box_margin, r.h * args.box_margin
                        clipped.append(m & box_mask(im.shape[0], im.shape[1], r.x - mx, r.y - my,
                                                    r.w + 2 * mx, r.h + 2 * my))
                    masks = clipped
            for r, m, b, s in zip(chunk.itertuples(), masks, bmasks, scores):
                cv2.imwrite(str(out_dir / f"{int(r.frame):06d}.png"), m * 255)
                rows.append([int(r.frame), f"{float(s):.4f}", int(m.sum()), int(b.sum())])
        tmp = done_marker.with_suffix(".tmp")
        with open(tmp, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["frame", "gt_score", "mask_area", "box_area"])
            wr.writerows(rows)
        tmp.rename(done_marker)
        print(name, f"{len(rows)} masks", flush=True)


if __name__ == "__main__":
    main()
