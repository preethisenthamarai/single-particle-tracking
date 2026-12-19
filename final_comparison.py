"""Cumulative ablation on TEST seeds 0-9 (peaks 80 and 250, 60 frames = 20 movies).
Each row adds one change to the row above; deltas are paired (same movies)."""
import numpy as np, pandas as pd
from spt.experiment import run_once

STEPS = [
    ("baseline", dict()),
    ("+ nms 2", dict(nms=2)),
    ("+ max_disp 3", dict(nms=2, max_disp=3.0)),
    ("+ gap closing (max_gap 2)", dict(nms=2, max_disp=3.0, max_gap=2)),
    ("+ Gaussian-fit localisation", dict(nms=2, max_disp=3.0, max_gap=2, refine="gaussian")),
]
runs = {}
for name, kw in STEPS:
    res = []
    for peak in (80, 250):
        for seed in range(10):
            _, s = run_once(seed, peak=peak, n_frames=60, **kw)
            res.append(dict(accuracy=s["n_correct"] / s["n_matched"], recovery=s["recovery"],
                            fragmentation=s["fragmentation"], loc_median=np.nan))
    runs[name] = pd.DataFrame(res)
rows = []; prev = None
for name, _ in STEPS:
    r = runs[name]
    d = (r.accuracy - runs[prev].accuracy) if prev else None
    rows.append(dict(step=name, accuracy=r.accuracy.mean(), accuracy_sd=r.accuracy.std(),
                     paired_acc_change=d.mean() if prev else np.nan,
                     paired_acc_change_se=d.std() / np.sqrt(len(d)) if prev else np.nan,
                     recovery=r.recovery.mean(), fragmentation=r.fragmentation.mean()))
    prev = name
out = pd.DataFrame(rows).round(3)
out.to_csv("results/final_comparison.csv", index=False)
print(out.to_string(index=False))
