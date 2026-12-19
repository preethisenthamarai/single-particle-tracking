"""Track statistics: MSD, diffusion coefficient, anomalous exponent, classification."""
import numpy as np
import pandas as pd


def msd(xy_um, max_lag):
    """Time-averaged MSD (um^2) for lags 1..max_lag frames.

    xy_um is an (n, 2) array indexed by frame; rows that are NaN (missed frames)
    are skipped, so tracks with gaps are handled correctly.
    Returns (lags, msd values); lags with no valid pairs are dropped.
    """
    n = len(xy_um)
    lags, vals = [], []
    for l in range(1, min(max_lag, n - 1) + 1):
        s = np.sum((xy_um[l:] - xy_um[:-l]) ** 2, axis=1)
        s = s[~np.isnan(s)]
        if len(s):
            lags.append(l); vals.append(s.mean())
    return np.array(lags), np.array(vals)


def track_array(g, pixel_um):
    """Frame-indexed (n_span, 2) position array in um, NaN where the track has a gap."""
    f = g.frame.to_numpy()
    arr = np.full((f.max() - f.min() + 1, 2), np.nan)
    arr[f - f.min()] = g[["x", "y"]].to_numpy() * pixel_um
    return arr


def analyse_tracks(tracks, pixel_um=0.1, dt=0.1, fit_lags=4, alpha_thr=1.4, min_len=8):
    """Per-track D (um^2/s), alpha, net speed; class from an alpha threshold.

    Tracks with fewer than min_len detections are not analysed.
    """
    rows = []
    for tid, g in tracks.groupby("track"):
        g = g.sort_values("frame")
        if len(g) < min_len:
            continue
        arr = track_array(g, pixel_um)
        lags, m = msd(arr, max_lag=max(fit_lags, len(arr) // 4))
        lags, m = lags[:fit_lags], m[:fit_lags]
        if len(lags) < 3 or np.any(m <= 0):
            continue
        t = lags * dt
        # MSD = 4 D t + offset  (2-D, offset absorbs localisation error)
        slope, _ = np.polyfit(t, m, 1)
        alpha = np.polyfit(np.log(t), np.log(m), 1)[0]
        span = (g.frame.max() - g.frame.min()) * dt
        speed = np.linalg.norm(arr[-1] - arr[0]) / span  # net velocity (ends are always valid)
        rows.append(dict(track=tid, n=len(g), D=slope / 4, alpha=alpha, speed=speed,
                         cls="directed" if alpha > alpha_thr else "diffusive"))
    return pd.DataFrame(rows, columns=["track", "n", "D", "alpha", "speed", "cls"])
