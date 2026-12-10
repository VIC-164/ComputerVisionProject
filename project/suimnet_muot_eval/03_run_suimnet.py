"""Stage 3: run pretrained SUIM-Net on the sampled frames.

Preprocessing follows the SUIM repo's test_suimnet.py: RGB, resize to the
network size (no aspect-ratio padding), scale to [0, 1].

Writes WORK/preds/<base>/<video>.npz with
  frames: (N,) frame numbers
  probs:  (N, H, W, 5) uint8 sigmoid scores x 255, channels RO, FV, HD, RI, WR
Safe to re-run.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from common import shard
from suimnet_tf2 import CKPT_NAMES, INPUT_SIZES, load_suimnet


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", required=True)
    ap.add_argument("--base", default="VGG", choices=["VGG", "RSB"])
    ap.add_argument("--ckpt", required=True,
                    help="folder containing suimnet_vgg5.hdf5 / suimnet_rsb5.hdf5, or the .hdf5 file itself")
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    import tensorflow as tf
    print("TF", tf.__version__, "GPUs:", tf.config.list_physical_devices("GPU"))

    ckpt = Path(args.ckpt)
    if ckpt.is_dir():
        ckpt = ckpt / CKPT_NAMES[args.base]
    model = load_suimnet(args.base, ckpt)
    im_w, im_h = INPUT_SIZES[args.base]

    work = Path(args.work)
    out_dir = work / "preds" / args.base
    out_dir.mkdir(parents=True, exist_ok=True)
    index_files = shard(sorted((work / "index").glob("Video_*.csv")))
    print(f"{len(index_files)} videos in this shard")

    for idx_path in index_files:
        name = idx_path.stem
        out_path = out_dir / f"{name}.npz"
        if out_path.exists():
            print(name, "skipped")
            continue
        frames = pd.read_csv(idx_path)["frame"].to_numpy()
        probs = np.zeros((len(frames), im_h, im_w, 5), np.uint8)
        for s in range(0, len(frames), args.batch_size):
            batch = np.stack([
                np.asarray(Image.open(work / "frames" / name / f"{f:06d}.jpg").convert("RGB")
                           .resize((im_w, im_h), Image.BICUBIC), np.float32) / 255.0
                for f in frames[s:s + args.batch_size]])
            p = model.predict_on_batch(batch)
            probs[s:s + len(batch)] = np.clip(np.rint(np.asarray(p) * 255), 0, 255).astype(np.uint8)
        tmp = out_dir / f"{name}.tmp.npz"
        np.savez_compressed(tmp, frames=frames, probs=probs)
        tmp.rename(out_path)
        print(name, f"{len(frames)} frames", flush=True)


if __name__ == "__main__":
    main()
