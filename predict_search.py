"""Does velocity-predicted linking reduce identity swaps? DEV seeds 100-119."""
import pandas as pd
from spt.experiment import run_once
CONFIGS = {
    "baseline": dict(),
    "tuned (nms 2, disp 3, gap 2)": dict(nms=2, max_disp=3.0, max_gap=2),
    "tuned + predict": dict(nms=2, max_disp=3.0, max_gap=2, predict=True),
    "tuned(disp 2) + predict": dict(nms=2, max_disp=2.0, max_gap=2, predict=True),
}
rows = []
for name, kw in CONFIGS.items():
    r = pd.DataFrame([run_once(seed, peak=peak, n_frames=60, **kw)[1]
                      for peak in (80, 250) for seed in range(100, 120)])
    rows.append(dict(config=name, accuracy=r.n_correct.sum() / r.n_matched.sum(), impure_frac=r.impure_frac.mean(),
                     recovery=r.recovery.mean(), fragmentation=r.fragmentation.mean()))
out = pd.DataFrame(rows).round(3); out.to_csv("results/predict_search_dev.csv", index=False)
print(out.to_string(index=False))
