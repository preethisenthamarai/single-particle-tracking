"""Item 7: does gap closing reduce fragmentation? Choose combination on DEV seeds."""
import pandas as pd
from spt.experiment import run_once

DEV = range(100, 120)
CONFIGS = {
    "nms 2, max_disp 5, gap 0": dict(nms=2, max_disp=5.0, max_gap=0),
    "nms 2, max_disp 5, gap 1": dict(nms=2, max_disp=5.0, max_gap=1),
    "nms 2, max_disp 5, gap 2": dict(nms=2, max_disp=5.0, max_gap=2),
    "nms 2, max_disp 3, gap 0": dict(nms=2, max_disp=3.0, max_gap=0),
    "nms 2, max_disp 3, gap 1": dict(nms=2, max_disp=3.0, max_gap=1),
    "nms 2, max_disp 3, gap 2": dict(nms=2, max_disp=3.0, max_gap=2),
    "nms 2, max_disp 3, gap 3": dict(nms=2, max_disp=3.0, max_gap=3),
}
rows = []
for name, kw in CONFIGS.items():
    res = [run_once(seed, peak=peak, n_frames=60, **kw)[1] for peak in (80, 250) for seed in DEV]
    r = pd.DataFrame(res)
    rows.append(dict(config=name, accuracy=r.n_correct.sum() / r.n_matched.sum(),
                     recovery=r.recovery.mean(), fragmentation=r.fragmentation.mean(),
                     false_track_frac=r.false_track_frac.mean()))
out = pd.DataFrame(rows).round(3)
out.to_csv("results/gap_search_dev.csv", index=False)
print(out.to_string(index=False))
