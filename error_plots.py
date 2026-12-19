"""Item 1 figure: accuracy vs track length, alpha of wrong tracks, accuracy vs track purity.
Reads results/error_tracks_dev.csv (written by error_analysis.py; baseline pipeline, dev seeds)."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

df = pd.read_csv("results/error_tracks_dev.csv")
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

bins = [7, 12, 16, 20, 30, 45, 200]
df["lenbin"] = pd.cut(df.n, bins)
g = df.groupby("lenbin", observed=True).correct.agg(["mean", "size"])
se = np.sqrt(g["mean"] * (1 - g["mean"]) / g["size"])
lab = [f"{int(i.left) + 1}-{int(i.right)}" for i in g.index]
ax[0].errorbar(range(len(g)), g["mean"], yerr=se, marker="o", capsize=3)
ax[0].set_xticks(range(len(g))); ax[0].set_xticklabels(lab); ax[0].set_ylim(0.85, 1.0)
ax[0].set_xlabel("track length (frames)"); ax[0].set_ylabel("classification accuracy")
ax[0].set_title("A. Accuracy vs track length (±1 SE)\nonly the shortest bin is lower")

bw = np.linspace(-0.3, 2.1, 30)
for true, c in (("diffusive", "tab:blue"), ("directed", "tab:red")):
    d = df[df.true == true]
    ax[1].hist(d[d.correct].alpha, bins=bw, alpha=.35, color=c, label=f"{true}, correct")
    ax[1].hist(d[~d.correct].alpha, bins=bw, histtype="step", lw=2, color=c, label=f"{true}, WRONG")
ax[1].axvline(1.4, color="k", ls="--", lw=1); ax[1].set_yscale("log")
ax[1].set_xlabel("estimated α"); ax[1].set_ylabel("tracks (log)")
ax[1].set_title("B. Wrong tracks sit next to the α = 1.4 threshold"); ax[1].legend(fontsize=7)

df["pbin"] = pd.cut(df.purity, [0, .6, .8, .95, 1.0])
g = df.groupby("pbin", observed=True).correct.agg(["mean", "size"])
ax[2].bar(range(len(g)), g["mean"], color="tab:green")
for i, (m, n) in enumerate(zip(g["mean"], g["size"])):
    ax[2].text(i, m + 0.01, f"{m:.2f}\n(n={n})", ha="center", fontsize=8)
ax[2].set_xticks(range(len(g))); ax[2].set_xticklabels(["<=0.6", "0.6-0.8", "0.8-0.95", ">0.95"])
ax[2].set_ylim(0, 1.15); ax[2].set_xlabel("track purity (fraction of detections from one particle)")
ax[2].set_ylabel("classification accuracy"); ax[2].set_title("C. Accuracy vs track purity")
plt.tight_layout(); plt.savefig("results/error_analysis.png", dpi=130)
