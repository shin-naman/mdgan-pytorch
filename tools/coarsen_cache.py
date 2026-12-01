"""Write a coarser copy of a preprocessed cache: every `factor` consecutive steps summed, from step 0.

The sums are mdgan.data.dataset.coarsen(displacements, factor, phase=0), taken in float64 and stored as float32,
so the result is the data the step_skip = factor path builds from the fine cache (phase_mode single), on a grid of
factor * dt. Steps left over at the end (fewer than `factor`) are dropped. meta keeps the source's meta and adds
the source file name, its md5, the factor and the steps dropped.

Used for DC50 (Batch 12): a 1 ps cache, 1280 x 89963 x 3 (1.4 GB), becomes 1280 x 8996 x 3 on 10 ps (140 MB),
the same form as PE.npz.

    PYTHONPATH=src python tools/coarsen_cache.py data/cache/DC50.npz 10 data/cache/DC50_10ps.npz
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np


def md5(path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None) -> int:
    from mdgan.data.dataset import coarsen
    from mdgan.data.preprocess import SystemData
    from mdgan.train import load_system

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("source", help="preprocessed cache .npz")
    ap.add_argument("factor", type=int, help="steps summed into one")
    ap.add_argument("out", help="cache .npz to write")
    args = ap.parse_args(argv)
    if Path(args.out).exists():
        raise SystemExit(f"{args.out} exists; remove it first")
    src = load_system(args.source)
    d = coarsen(src.displacements.astype(np.float64), args.factor, 0).astype(np.float32)
    dropped = src.n_steps - d.shape[1] * args.factor
    meta = {**src.meta, "coarsened_from": Path(args.source).name, "coarsened_from_md5": md5(args.source),
            "coarsen_factor": args.factor, "coarsen_phase": 0, "coarsen_steps_dropped_at_end": dropped,
            "n_steps": d.shape[1], "n_frames": d.shape[1] + 1, "dt_ps": src.dt_ps * args.factor}
    SystemData(name=src.name, displacements=d, dt_ps=src.dt_ps * args.factor, box_nm=src.box_nm, meta=meta).save(args.out)
    print(f"{src.name}: {src.displacements.shape} at {src.dt_ps} ps -> {d.shape} at {src.dt_ps * args.factor} ps "
          f"({dropped} steps dropped at the end) -> {args.out}  md5 {md5(args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
