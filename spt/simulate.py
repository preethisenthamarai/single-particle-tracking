"""Synthetic fluorescence microscopy movie with known ground truth.

Two populations of particles mimic intracellular cargo:
  * 'diffusive' : Brownian motion (free diffusion in cytoplasm)
  * 'directed'  : motor-driven transport (constant drift + small diffusion)
"""
import numpy as np
import pandas as pd


def simulate_movie(n_frames=60, size=128, n_diffusive=15, n_directed=15,
                   pixel_um=0.1, dt=0.1, D=0.01, v=1.0, sigma_psf=1.5,
                   peak=250.0, background=100.0, read_noise=5.0, seed=0):
    """Return (movie[T,H,W] float32, truth DataFrame[particle,frame,x,y,type]).

    D in um^2/s, v in um/s. Positions in pixels.
    """
    rng = np.random.default_rng(seed)
    rows = []
    pid = 0
    for kind, n in (("diffusive", n_diffusive), ("directed", n_directed)):
        for _ in range(n):
            start = int(rng.integers(0, n_frames // 3))
            length = int(rng.integers(n_frames // 2, n_frames - start + 1))
            xy = rng.uniform(15, size - 15, 2)
            theta = rng.uniform(0, 2 * np.pi)
            drift = (v * dt / pixel_um) * np.array([np.cos(theta), np.sin(theta)]) if kind == "directed" else np.zeros(2)
            step_sd = np.sqrt(2 * D * dt) / pixel_um
            for k in range(length):
                if k > 0:
                    xy = xy + drift + rng.normal(0, step_sd, 2)
                if not (4 < xy[0] < size - 4 and 4 < xy[1] < size - 4):
                    break  # particle left the field of view
                rows.append((pid, start + k, xy[0], xy[1], kind))
            pid += 1
    truth = pd.DataFrame(rows, columns=["particle", "frame", "x", "y", "type"])

    yy, xx = np.mgrid[0:size, 0:size]
    clean = np.full((n_frames, size, size), background, dtype=np.float64)
    for r in truth.itertuples():
        x0, y0 = int(round(r.x)), int(round(r.y))
        sl_y = slice(max(y0 - 6, 0), min(y0 + 7, size))
        sl_x = slice(max(x0 - 6, 0), min(x0 + 7, size))
        g = np.exp(-((xx[sl_y, sl_x] - r.x) ** 2 + (yy[sl_y, sl_x] - r.y) ** 2) / (2 * sigma_psf ** 2))
        clean[r.frame, sl_y, sl_x] += peak * g
    movie = rng.poisson(clean) + rng.normal(0, read_noise, clean.shape)
    return movie.astype(np.float32), truth
