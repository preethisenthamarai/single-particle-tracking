"""Run the full pipeline on a simulated movie (default) or on your own TIFF movie.

  python run_pipeline.py                       # synthetic demo + validation
  python run_pipeline.py --tiff movie.tif --pixel-um 0.11 --dt 0.05
"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from spt.config import PIPELINE
from spt.simulate import simulate_movie
from spt.detect import detect_movie
from spt.track import link
from spt.analyze import analyse_tracks, msd, track_array
from spt.evaluate import evaluate, localisation_stats

p = argparse.ArgumentParser()
p.add_argument("--tiff"); p.add_argument("--pixel-um", type=float, default=0.1)
p.add_argument("--dt", type=float, default=0.1); p.add_argument("--seed", type=int, default=0)
p.add_argument("--refine", choices=["centroid", "gaussian"], default="gaussian")
p.add_argument("--out", default="results")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)

truth = None
if a.tiff:
    from spt.io import load_tiff
    movie = load_tiff(a.tiff)
else:
    movie, truth = simulate_movie(seed=a.seed, pixel_um=a.pixel_um, dt=a.dt)

det = detect_movie(movie, refine=a.refine, nms=PIPELINE["nms"])
tracks = link(det, max_disp=PIPELINE["max_disp"], max_gap=PIPELINE["max_gap"])
stats = analyse_tracks(tracks, a.pixel_um, a.dt)
summary = dict(frames=len(movie), detections=len(det), tracks=int(tracks.track.nunique()),
               analysed_tracks=len(stats), settings=dict(PIPELINE, refine=a.refine))
for c in ("diffusive", "directed"):
    s = stats[stats.cls == c]
    summary[c] = dict(n=len(s), median_D_um2_s=float(s.D.median()) if len(s) else None,
                      median_speed_um_s=float(s.speed.median()) if len(s) else None)
if truth is not None:
    stats, ev = evaluate(tracks, stats, truth)
    summary["validation"] = dict(ev, **localisation_stats(det, truth))
    summary["true_D_um2_s"] = 0.01; summary["true_speed_um_s"] = 1.0

json.dump(summary, open(f"{a.out}/summary.json", "w"), indent=2, default=float)
stats.to_csv(f"{a.out}/track_stats.csv", index=False)
print(json.dumps(summary, indent=2, default=float))

# ---- figures ----
col = {"diffusive": "tab:blue", "directed": "tab:red"}
cls = dict(zip(stats.track, stats.cls))
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
mid = len(movie) // 2
ax[0].imshow(movie[mid], cmap="gray"); d = det[det.frame == mid]
ax[0].scatter(d.x, d.y, s=80, facecolors="none", edgecolors="yellow"); ax[0].set_title("Detections (mid frame)")
ax[1].imshow(movie.mean(0), cmap="gray")
for tid, g in tracks.groupby("track"):
    ax[1].plot(g.x, g.y, color=col.get(cls.get(tid), "gray"), lw=1)
ax[1].set_title("Tracks: blue=diffusive, red=directed")
for tid, g in tracks.groupby("track"):
    if tid in cls:
        l, m = msd(track_array(g.sort_values("frame"), a.pixel_um), 12)
        ax[2].plot(l * a.dt, m, color=col[cls[tid]], alpha=.5)
ax[2].set_xscale("log"); ax[2].set_yscale("log")
ax[2].set_xlabel("lag (s)"); ax[2].set_ylabel("MSD (um^2)"); ax[2].set_title("Per-track MSD")
plt.tight_layout(); plt.savefig(f"{a.out}/overview.png", dpi=130); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
for c in col:
    s = stats[stats.cls == c]
    ax[0].hist(s.alpha, bins=15, alpha=.6, color=col[c], label=c)
    ax[1].hist(s.D, bins=15, alpha=.6, color=col[c], label=c)
ax[0].set_xlabel("anomalous exponent alpha"); ax[1].set_xlabel("D (um^2/s)")
ax[0].legend(); plt.tight_layout(); plt.savefig(f"{a.out}/statistics.png", dpi=130)
