"""Stage 1: sample frames from MUOT_3M videos and record their boxes.

Writes, for every video in the split:
  WORK/frames/<video>/<frame:06d>.jpg   sampled frames (target present only)
  WORK/index/<video>.csv                frame, x, y, w, h (in saved-frame pixels), width, height

Safe to re-run: videos that already have an index file are skipped.
"""
import argparse
import csv
from pathlib import Path

import cv2

from common import box_present, list_videos, load_boxes, shard


def extract_video(vdir, work, stride, max_side, max_frames):
    name = vdir.name
    index_path = work / "index" / f"{name}.csv"
    if index_path.exists():
        return "skipped"
    boxes = load_boxes(vdir / "groundtruth.txt")
    mp4 = vdir / f"{name}.mp4"
    if not mp4.exists():
        return "no mp4"
    out_dir = work / "frames" / name
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(mp4))
    n_total = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or len(boxes), len(boxes))
    rows, saved = [], 0
    for i in range(n_total):
        wanted = i % stride == 0 and box_present(boxes[i])
        if not wanted:
            if not cap.grab():          # decode-free skip, much faster than seeking
                break
            continue
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        scale = min(1.0, max_side / max(h, w))
        if scale < 1.0:
            frame = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        fh, fw = frame.shape[:2]
        x, y, bw, bh = boxes[i] * scale
        cv2.imwrite(str(out_dir / f"{i:06d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        rows.append([i, f"{x:.2f}", f"{y:.2f}", f"{bw:.2f}", f"{bh:.2f}", fw, fh])
        saved += 1
        if max_frames and saved >= max_frames:
            break
    cap.release()

    index_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = index_path.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "x", "y", "w", "h", "width", "height"])
        wr.writerows(rows)
    tmp.rename(index_path)              # only marks the video done once complete
    return f"{saved} frames"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", required=True, help="MUOT_3M download folder")
    ap.add_argument("--work", required=True, help="output folder for the pipeline")
    ap.add_argument("--split", default="test", choices=["train", "test"])
    ap.add_argument("--stride", type=int, default=30, help="keep every Nth frame")
    ap.add_argument("--max-side", type=int, default=1280, help="downscale frames to this long side")
    ap.add_argument("--max-frames-per-video", type=int, default=0, help="0 = no cap")
    ap.add_argument("--max-videos", type=int, default=0, help="0 = all (use a small number to test)")
    args = ap.parse_args()

    work = Path(args.work)
    videos = list_videos(args.data_root, args.split)
    if args.max_videos:
        videos = videos[: args.max_videos]
    videos = shard(videos)
    print(f"{len(videos)} videos in this shard")
    for vdir in videos:
        print(vdir.name, extract_video(vdir, work, args.stride, args.max_side,
                                       args.max_frames_per_video), flush=True)


if __name__ == "__main__":
    main()
