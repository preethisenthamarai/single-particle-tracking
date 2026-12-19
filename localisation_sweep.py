"""Item 6: centroid vs 2-D Gaussian-fit localisation accuracy as a function of SNR."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from spt.simulate import simulate_movie
from spt.detect import detect_movie
from spt.evaluate import localisation_stats
from spt.experiment import snr_of

PEAKS = [30, 50, 80, 150, 250]
SEEDS = range(8)
rows = []
for peak in PEAKS:
    for seed in SEEDS:
        movie, truth = simulate_movie(n_frames=30, peak=peak, seed=seed)
        for method in ("centroid", "gaussian"):
            det = detect_movie(movie, refine=method, nms=2)
            rows.append(dict(snr=round(snr_of(peak), 1), seed=seed, method=method,
                             **localisation_stats(det, truth)))
df = pd.DataFrame(rows)
df.to_csv("results/localisation_raw.csv", index=False)
g = df.groupby(["snr", "method"])
tab = g.agg(median_px=("median_px", "mean"), median_sd=("median_px", "std"),
            rmse_px=("rmse_px", "mean"), outlier_frac=("outlier_frac", "mean"),
            recall=("recall", "mean"), false_pos=("false_pos", "mean")).round(3).reset_index()
tab.to_csv("results/localisation_table.csv", index=False)
print(tab.to_string(index=False))

fig, ax = plt.subplots(figsize=(5.5, 4))
for m, c in (("centroid", "tab:orange"), ("gaussian", "tab:green")):
    t = tab[tab.method == m]
    ax.errorbar(t.snr, t.median_px, yerr=t.median_sd, marker="o", capsize=3, color=c, label=m)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("SNR (peak / background noise)")
ax.set_ylabel("median localisation error (px)"); ax.legend(); ax.set_title("Localisation precision vs SNR (mean +/- sd over 8 movies)")
plt.tight_layout(); plt.savefig("results/localisation.png", dpi=130)
