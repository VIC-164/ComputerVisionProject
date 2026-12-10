"""Stage 0: train SUIM-Net on the SUIM dataset (the original checkpoints are no longer online).

Follows the authors' recipe (train_suimnet.py / models/suim_net.py in the SUIM repo):
  - SUIM train_val images, 5 object categories RO, FV, HD, RI, WR as sigmoid channels
  - VGG16 encoder initialised from ImageNet (VGG variant) or RSB from scratch
  - Adam, learning rate 1e-4, binary cross-entropy, batch size 8
  - same augmentation (rotation 0.2, shifts/shear/zoom 0.05, horizontal flip)
Differences, all optional: 10% of train_val is held out for checkpoint selection
(the authors kept the lowest *training* loss) and steps per epoch default to 500
instead of 5000 (use --steps-per-epoch 5000 for the exact schedule, ~10x longer).

After training it scores the model on SUIM TEST: per-class IoU (comparable to the
paper's mIoU) and a region F-score (the paper's F is boundary-based, so expect it to differ).

Writes CKPT_DIR/suimnet_vgg5.hdf5 (or _rsb5) plus training history and test scores.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from common import SUIM_CLASSES
from metrics import iou

# SUIM RGB mask colour codes (each channel thresholded at 0.5), in SUIM_CLASSES order
CLASS_CODES = {"RO": (1, 0, 0), "FV": (1, 1, 0), "HD": (0, 0, 1), "RI": (1, 0, 1), "WR": (0, 1, 1)}


def mask_to_channels(mask_rgb):
    """(H, W, 3) uint8 SUIM mask -> (H, W, 5) float32 binary maps."""
    b = (mask_rgb[..., :3] > 127).astype(np.uint8)
    return np.stack([np.all(b == np.array(CLASS_CODES[c], np.uint8), axis=-1) for c in SUIM_CLASSES],
                    axis=-1).astype(np.float32)


def read_mask_rgb(path):
    """Read a SUIM mask as a 0/255 RGB colour-code image.

    Handles both the authors' colour masks (e.g. fish = yellow 255,255,0) and
    label masks storing the class id 0-7 directly, as some mirrors do. The ids
    are the same 3-bit codes (fish = 6 = binary 110), so they decode to colours.
    """
    im = Image.open(path)
    if im.mode == "P":
        im = im.convert("RGB")
    a = np.asarray(im)
    if a.max() <= 7:                                   # label mask, not colours
        lab = a if a.ndim == 2 else a[..., 0]
        a = np.stack([(lab >> 2) & 1, (lab >> 1) & 1, lab & 1], axis=-1).astype(np.uint8) * 255
    elif a.ndim == 2:
        a = np.stack([a] * 3, axis=-1)
    return Image.fromarray(np.ascontiguousarray(a[..., :3]).astype(np.uint8))


def load_split(folder, im_w, im_h):
    """Load images and masks from SUIM/<split>/{images,masks}, matched by file stem."""
    folder = Path(folder)
    masks = {p.stem: p for p in (folder / "masks").iterdir() if p.suffix.lower() in (".bmp", ".png")}
    X, Y, names, missing = [], [], [], []
    for p in sorted((folder / "images").iterdir()):
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
            continue
        if p.stem not in masks:
            missing.append(p.name)
            continue
        img = Image.open(p).convert("RGB").resize((im_w, im_h), Image.BILINEAR)
        m = read_mask_rgb(masks[p.stem]).resize((im_w, im_h), Image.NEAREST)
        X.append(np.asarray(img, np.uint8))
        Y.append(mask_to_channels(np.asarray(m, np.uint8)))
        names.append(p.stem)
    if missing:
        print(f"  {len(missing)} images in {folder.name} have no mask and were skipped: {missing[:5]}")
    return np.stack(X), np.stack(Y), names


def augmented_batches(X, Y, batch_size, seed=1):
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    aug = dict(rotation_range=0.2, width_shift_range=0.05, height_shift_range=0.05,
               shear_range=0.05, zoom_range=0.05, horizontal_flip=True, fill_mode="nearest")
    gi = ImageDataGenerator(**aug).flow(X.astype(np.float32), batch_size=batch_size, seed=seed)
    gm = ImageDataGenerator(**aug).flow(Y, batch_size=batch_size, seed=seed)   # same seed = same transforms
    for xb, yb in zip(gi, gm):
        yield xb / 255.0, (yb > 0.5).astype(np.float32)


def score_test(model, X, Y, batch_size=8):
    """Per-class F-score (pixel P/R) and IoU, averaged over images containing that class."""
    pred = model.predict(X.astype(np.float32) / 255.0, batch_size=batch_size, verbose=0) > 0.5
    out = {}
    for k, c in enumerate(SUIM_CLASSES):
        f, ious = [], []
        for p, g in zip(pred[..., k], Y[..., k] > 0.5):
            if not g.any():
                continue
            tp = np.logical_and(p, g).sum()
            prec = tp / p.sum() if p.sum() else 0.0
            rec = tp / g.sum()
            f.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
            ious.append(iou(p, g))
        out[c] = {"images": len(f), "F": float(np.mean(f)) if f else None,
                  "IoU": float(np.mean(ious)) if ious else None}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suim-root", required=True, help="folder containing train_val/ and TEST/")
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--base", default="VGG", choices=["VGG", "RSB"])
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--steps-per-epoch", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--val-frac", type=float, default=0.1, help="0 = select on training loss like the authors")
    ap.add_argument("--no-imagenet", action="store_true", help="skip ImageNet init (testing only)")
    args = ap.parse_args()

    import tensorflow as tf
    from suimnet_tf2 import CKPT_NAMES, INPUT_SIZES, build_suimnet
    print("TF", tf.__version__, "GPUs:", tf.config.list_physical_devices("GPU"))
    tf.keras.utils.set_random_seed(1)

    im_w, im_h = INPUT_SIZES[args.base]
    root = Path(args.suim_root)
    print("Loading SUIM train_val ...")
    X, Y, _ = load_split(root / "train_val", im_w, im_h)
    print(f"  {len(X)} images; pixels per class: "
          + ", ".join(f"{c} {Y[..., k].mean():.1%}" for k, c in enumerate(SUIM_CLASSES)))
    if Y.mean() < 1e-4:
        raise SystemExit("The masks were read as (almost) empty, so training would learn nothing. "
                         "Check the mask files in train_val/masks.")

    rng = np.random.default_rng(1)
    order = rng.permutation(len(X))
    n_val = int(round(len(X) * args.val_frac))
    val_idx, tr_idx = order[:n_val], order[n_val:]

    model = build_suimnet(args.base, vgg_weights=None if args.no_imagenet or args.base == "RSB" else "imagenet")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
                  loss="binary_crossentropy", metrics=["accuracy"])

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / CKPT_NAMES[args.base]
    monitor = "val_loss" if n_val else "loss"
    callbacks = [tf.keras.callbacks.ModelCheckpoint(str(ckpt_path), monitor=monitor, save_best_only=True,
                                                    save_weights_only=True, verbose=1),
                 tf.keras.callbacks.CSVLogger(str(ckpt_dir / f"train_history_{args.base}.csv"))]
    val_data = (X[val_idx].astype(np.float32) / 255.0, Y[val_idx]) if n_val else None

    model.fit(augmented_batches(X[tr_idx], Y[tr_idx], args.batch_size),
              steps_per_epoch=args.steps_per_epoch, epochs=args.epochs,
              validation_data=val_data, callbacks=callbacks, verbose=2)
    print("Best checkpoint:", ckpt_path)

    test_dir = root / "TEST"
    if test_dir.exists():
        model.load_weights(str(ckpt_path))
        Xt, Yt, _ = load_split(test_dir, im_w, im_h)
        scores = score_test(model, Xt, Yt)
        (ckpt_dir / f"suim_test_scores_{args.base}.json").write_text(json.dumps(scores, indent=2))
        print("\nSUIM TEST (IoU is comparable to the SUIM paper; F here is region-based, not boundary):")
        for c, s in scores.items():
            if s["F"] is not None:
                print(f"  {c}: F = {100 * s['F']:.1f}  IoU = {100 * s['IoU']:.1f}  ({s['images']} images)")


if __name__ == "__main__":
    main()
