"""Frame-to-frame linking with the Hungarian algorithm, with optional gap closing."""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def link(detections, max_disp=5.0, min_len=8, max_gap=0, gap_penalty=1.0, predict=False):
    """Link detections into tracks. Returns DataFrame with a 'track' column.

    max_disp : maximum displacement (px) between consecutive frames
    max_gap  : number of consecutive missed frames a track may survive (0 = none)
    A track that was last seen g frames ago may be matched within max_disp*sqrt(g) px,
    with a small extra cost (gap_penalty px per skipped frame) so that tracks seen
    in the previous frame are preferred.
    predict  : if True, match detections to each track's predicted position
               (last position + smoothed velocity * frames since last seen), which
               helps keep identities when a moving particle passes another one.
    """
    det = detections.sort_values("frame").reset_index(drop=True)
    frames = det.frame.to_numpy()
    xy = det[["x", "y"]].to_numpy()
    track = np.full(len(det), -1)
    last_pos, last_frame, last_vel = {}, {}, {}
    next_id = 0
    for t in np.unique(frames):
        idx = np.flatnonzero(frames == t)
        pts = xy[idx]
        for i in [i for i, f in last_frame.items() if t - f > max_gap + 1]:
            del last_pos[i], last_frame[i], last_vel[i]
        ids = list(last_pos)
        assigned = set()
        if ids:
            prev = np.array([last_pos[i] for i in ids])
            gap = np.array([t - last_frame[i] for i in ids], dtype=float)[:, None]
            vel = np.array([last_vel[i] for i in ids])
            d = cdist(prev + vel * gap if predict else prev, pts)
            gate = max_disp * np.sqrt(gap)
            cost = np.where(d > gate, 1e6, d + gap_penalty * (gap - 1))
            r, c = linear_sum_assignment(cost)
            for ri, ci in zip(r, c):
                if d[ri, ci] <= gate[ri, 0]:
                    track[idx[ci]] = ids[ri]
                    v_obs = (pts[ci] - last_pos[ids[ri]]) / gap[ri, 0]
                    last_vel[ids[ri]] = 0.5 * last_vel[ids[ri]] + 0.5 * v_obs
                    last_pos[ids[ri]], last_frame[ids[ri]] = pts[ci], t
                    assigned.add(ci)
        for ci in range(len(pts)):
            if ci not in assigned:
                track[idx[ci]] = next_id
                last_pos[next_id], last_frame[next_id], last_vel[next_id] = pts[ci], t, np.zeros(2)
                next_id += 1
    det["track"] = track
    lengths = det.groupby("track").frame.transform("count")
    det = det[lengths >= min_len].copy()
    det["track"] = det.groupby("track").ngroup()  # renumber 0..N-1
    return det.reset_index(drop=True)
