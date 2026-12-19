"""Item 3: SNR x movie-length sweep, 10 TEST seeds (0-9), mean +/- sd across seeds.

  python sweep.py --config tuned      # nms 2, max_disp 3, max_gap 2
  python sweep.py --config baseline   # original settings

Metrics per movie, then mean +/- sd over the 10 movies:
  accuracy      fraction of analysed tracks (matched to a true particle) classified correctly
  recovery      fraction of true particles (>= 8 frames) matched by >= 1 analysed track
  fragmentation analysed tracks per recovered particle (1.0 ideal, > 1 = broken tracks)
SNR = peak amplitude / sqrt(background + read_noise^2).
"""
import argparse
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from spt.experiment import run_once, snr_of
from spt.config import BASELINE, PIPELINE

ap = argparse.ArgumentParser(); ap.add_argument("--config", choices=["baseline", "tuned"], default="tuned")
cfg = BASELINE if ap.parse_args().config == "baseline" else PIPELINE
name = "baseline" if cfg is BASELINE else "tuned"

PEAKS = [30, 50, 80, 150, 250]
FRAMES = [20, 30, 45, 60, 100]
SEEDS = range(10)
rows = []
for peak in PEAKS:
    for nf in FRAMES:
        for seed in SEEDS:
            _, s = run_once(seed, peak=peak, n_frames=nf, **cfg)
            rows.append(dict(snr=round(snr_of(peak), 1), frames=nf, seed=seed,
                             accuracy=s["n_correct"] / s["n_matched"] if s["n_matched"] else np.nan,
                             recovery=s["recovery"], fragmentation=s["fragmentation"],
                             n_tracks=s["n_tracks"]))
df = pd.DataFrame(rows)
df.to_csv(f"results/sweep_{name}_raw.csv", index=False)
g = df.groupby(["snr", "frames"])
mean = g[["accuracy", "recovery", "fragmentation"]].mean()
sd = g[["accuracy", "recovery", "fragmentation"]].std()
mean.round(3).join(sd.round(3), rsuffix="_sd").to_csv(f"results/sweep_{name}_summary.csv")
for m in ("accuracy", "recovery", "fragmentation"):
    print(f"\n{m} (mean over 10 movies; rows SNR, cols frames)\n", mean[m].unstack().round(2))

fig, ax = plt.subplots(1, 3, figsize=(17, 4.4))
specs = [("accuracy", "Classification accuracy", 0.7, 1.0, "viridis"),
         ("recovery", "Particle recovery", 0.0, 1.0, "viridis"),
         ("fragmentation", "Fragmentation (tracks per particle)", 1.0, 2.0, "viridis_r")]
for a, (m, title, lo, hi, cm) in zip(ax, specs):
    M, S = mean[m].unstack(), sd[m].unstack()
    im = a.imshow(M.values.astype(float), vmin=lo, vmax=hi, cmap=cm, origin="lower", aspect="auto")
    a.set_xticks(range(len(M.columns))); a.set_xticklabels(M.columns)
    a.set_yticks(range(len(M.index))); a.set_yticklabels(M.index)
    a.set_xlabel("movie length (frames)"); a.set_ylabel("SNR"); a.set_title(f"{title} [{name}]")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            a.text(j, i, f"{M.values[i, j]:.2f}\n±{S.values[i, j]:.2f}", ha="center", va="center", fontsize=8,
                   color="w" if ((M.values[i, j] - lo) / (hi - lo) if not cm.endswith("_r") else 1 - (M.values[i, j] - lo) / (hi - lo)) < 0.5 else "k")
    plt.colorbar(im, ax=a)
plt.tight_layout(); plt.savefig(f"results/sweep_{name}.png", dpi=130)
