"""Shared helpers for the SUIM-Net on MUOT_3M evaluation pipeline."""
import os
import re
from pathlib import Path

import numpy as np

# SUIM-Net 5-class checkpoints output one sigmoid map per object category,
# in this channel order (see test_suimnet.py in the SUIM repo).
SUIM_CLASSES = ["RO", "FV", "HD", "RI", "WR"]
SUIM_CLASS_NAMES = {
    "RO": "robots / instruments",
    "FV": "fish and vertebrates",
    "HD": "human divers",
    "RI": "reefs and invertebrates",
    "WR": "wrecks and ruins",
}


def load_boxes(path):
    """Read a MUOT_3M groundtruth.txt into an (N, 4) float array of x, y, w, h.

    Unparseable lines become NaN rows so frame indices stay aligned.
    """
    rows = []
    for line in Path(path).read_text().strip().splitlines():
        vals = [v for v in re.split(r"[,\s]+", line.strip()) if v]
        try:
            rows.append([float(v) for v in vals[:4]])
        except ValueError:
            rows.append([np.nan] * 4)
    return np.asarray(rows, dtype=np.float64).reshape(-1, 4)


def box_present(box):
    """True when a box describes a visible target (not absent / zero-size)."""
    return bool(np.all(np.isfinite(box)) and box[2] > 0 and box[3] > 0)


def list_videos(data_root, split):
    return sorted(p for p in (Path(data_root) / split).glob("Video_*") if p.is_dir())


def shard(items, shard_id=None, num_shards=None):
    """Split work across a Slurm array. Defaults come from the environment."""
    if shard_id is None:
        shard_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
    if num_shards is None:
        num_shards = int(os.environ.get("NUM_SHARDS", 1))
    return items[shard_id::num_shards]
