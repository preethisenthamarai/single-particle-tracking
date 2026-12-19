"""Compare pipeline output with simulation ground truth."""
import numpy as np
import pandas as pd


def match_detections(det, truth, tol=2.0):
    """Nearest truth particle (same frame, within tol px) for every detection.
    Returns (particle id or -1, distance) arrays aligned with det rows."""
    t_by_frame = {f: g for f, g in truth.groupby("frame")}
    part = np.full(len(det), -1); dist = np.full(len(det), np.nan)
    for i, r in enumerate(det.itertuples()):
        tr = t_by_frame.get(r.frame)
        if tr is None:
            continue
        d = np.hypot(tr.x.to_numpy() - r.x, tr.y.to_numpy() - r.y)
        j = d.argmin()
        if d[j] <= tol:
            part[i], dist[i] = tr.particle.iloc[j], d[j]
    return part, dist


def localisation_stats(det, truth, tol=2.0, outlier_px=1.0):
    """Detection quality against truth.

    median_px   : median position error of matched detections (robust precision)
    rmse_px     : RMSE of matched detections (inflated by outliers)
    outlier_frac: fraction of matched detections with error > outlier_px
                  (typically merged or mismatched overlapping particles)
    recall      : matched detections / true particle-frames
    false_pos   : unmatched detections / all detections
    """
    part, dist = match_detections(det, truth, tol)
    ok = part >= 0
    d = dist[ok]
    return dict(median_px=float(np.median(d)) if ok.any() else np.nan,
                rmse_px=float(np.sqrt(np.mean(d ** 2))) if ok.any() else np.nan,
                outlier_frac=float(np.mean(d > outlier_px)) if ok.any() else np.nan,
                recall=float(ok.sum() / len(truth)),
                false_pos=float((~ok).sum() / max(len(det), 1)))


def evaluate(tracks, stats, truth, min_len=8):
    """Per-track table (with truth) and run-level summary.

    purity = fraction of a track's detections that belong to its majority particle.
    recovery = eligible true particles (>= min_len frames) matched by >= 1 analysed track.
    fragmentation = analysed tracks per recovered particle (1.0 ideal; >1 = broken tracks).
    """
    part, _ = match_detections(tracks, truth)
    tr = tracks.assign(particle=part)
    rows = []
    for tid, g in tr.groupby("track"):
        v = g.particle[g.particle >= 0]
        if len(v):
            vals, cnt = np.unique(v, return_counts=True)
            rows.append((tid, vals[cnt.argmax()], cnt.max() / len(g)))
        else:
            rows.append((tid, -1, 0.0))
    mp = pd.DataFrame(rows, columns=["track", "particle", "purity"])
    s = stats.merge(mp, on="track", how="left")
    ttype = truth.groupby("particle").type.first()
    s["true"] = s.particle.map(ttype)
    s["matched"] = s.particle >= 0
    s["correct"] = s.matched & (s.cls == s.true)
    elig = truth.groupby("particle").size()
    elig = set(elig[elig >= min_len].index)
    m = s[s.matched]
    recovered = set(m.particle) & elig
    summary = dict(n_tracks=len(s), n_matched=len(m),
                   accuracy=float(m.correct.mean()) if len(m) else np.nan,
                   recovery=len(recovered) / max(len(elig), 1),
                   fragmentation=len(m) / max(m.particle.nunique(), 1) if len(m) else np.nan,
                   false_track_frac=float((~s.matched).mean()) if len(s) else np.nan,
                   impure_frac=float((m.purity < 0.95).mean()) if len(m) else np.nan,
                   n_correct=int(m.correct.sum()))
    return s, summary
