"""Item 1 (fix): try fixes aimed at identity swaps, chosen on DEV seeds only."""
import pandas as pd
from spt.experiment import run_once

DEV = range(100, 120)
CONFIGS = {
    "baseline (max_disp 5, nms 4)": dict(),
    "max_disp 4": dict(max_disp=4.0),
    "max_disp 3": dict(max_disp=3.0),
    "max_disp 2.5": dict(max_disp=2.5),
    "nms 3": dict(nms=3),
    "nms 2": dict(nms=2),
    "max_disp 3 + nms 3": dict(max_disp=3.0, nms=3),
}
rows = []
for name, kw in CONFIGS.items():
    res = []
    for peak in (80, 250):
        for seed in DEV:
            _, s = run_once(seed, peak=peak, n_frames=60, **kw)
            res.append(s)
    r = pd.DataFrame(res)
    rows.append(dict(config=name, accuracy=r.n_correct.sum() / r.n_matched.sum(),
                     recovery=r.recovery.mean(), fragmentation=r.fragmentation.mean(),
                     false_track_frac=r.false_track_frac.mean(), loc_recall=r.loc_recall.mean()))
out = pd.DataFrame(rows).round(3)
out.to_csv("results/fix_search_dev.csv", index=False)
print(out.to_string(index=False))
