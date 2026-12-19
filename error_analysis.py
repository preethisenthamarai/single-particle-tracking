"""Item 1: where do the classification errors come from?

Uses DEV seeds (100-119) so that any fix is chosen on different data from the
TEST seeds (0-9) used for the final numbers in the README.
Writes results/error_tracks_dev.csv (one row per analysed track).
"""
import pandas as pd
from spt.experiment import run_once, snr_of

DEV_SEEDS = range(100, 120)
rows = []
for peak in (80, 250):
    for nf in (30, 60, 100):
        for seed in DEV_SEEDS:
            pt, _ = run_once(seed, peak=peak, n_frames=nf)
            pt = pt.assign(peak=peak, snr=round(snr_of(peak), 1), frames=nf, seed=seed)
            rows.append(pt)
df = pd.concat(rows, ignore_index=True)
df.to_csv("results/error_tracks_dev.csv", index=False)
print(len(df), "tracks;", "matched:", df.matched.sum(), " accuracy (matched):", round(df[df.matched].correct.mean(), 3))
