"""Item 2: check the MSD maths against cases with known answers."""
import numpy as np
import pandas as pd
from spt.analyze import msd, analyse_tracks

PIX, DT = 0.1, 0.1  # um/px, s/frame


def make_tracks(kind, n_tracks=300, n=60, D=0.05, v=1.0, seed=0):
    """Pure random walks (kind='walk') or constant-velocity drift + small noise (kind='drift')."""
    rng = np.random.default_rng(seed)
    rows = []
    for tid in range(n_tracks):
        if kind == "walk":
            step = rng.normal(0, np.sqrt(2 * D * DT) / PIX, (n, 2)); step[0] = 0
            xy = rng.uniform(20, 100, 2) + np.cumsum(step, axis=0)
        else:
            th = rng.uniform(0, 2 * np.pi)
            vel = v * DT / PIX * np.array([np.cos(th), np.sin(th)])
            xy = rng.uniform(20, 100, 2) + np.outer(np.arange(n), vel) + rng.normal(0, 0.1, (n, 2))
        rows += [(tid, f, x, y) for f, (x, y) in enumerate(xy)]
    return pd.DataFrame(rows, columns=["track", "frame", "x", "y"])


def test_msd_of_straight_line_is_exact():
    v = 1.0  # um/s
    xy = np.outer(np.arange(30) * DT * v, [1.0, 0.0])
    lags, m = msd(xy, 5)
    assert np.allclose(m, (v * lags * DT) ** 2)          # MSD = (v t)^2


def test_msd_skips_missing_frames():
    xy = np.outer(np.arange(30) * 0.1, [1.0, 0.0])
    full = msd(xy, 5)[1]
    xy[[5, 6, 17]] = np.nan                               # dropped frames
    assert np.allclose(msd(xy, 5)[1], full)               # straight line: same MSD from remaining pairs


def test_random_walk_gives_alpha_1_and_correct_D():
    st = analyse_tracks(make_tracks("walk", D=0.05), PIX, DT)
    assert 0.85 < st.alpha.median() < 1.15
    assert abs(st.D.median() - 0.05) / 0.05 < 0.15
    assert (st.cls == "diffusive").mean() > 0.9


def test_drift_gives_alpha_2_and_correct_speed():
    st = analyse_tracks(make_tracks("drift", v=1.0), PIX, DT)
    assert 1.85 < st.alpha.median() <= 2.05
    assert abs(st.speed.median() - 1.0) < 0.05
    assert (st.cls == "directed").all()


def test_D_scales_with_diffusion_coefficient():
    d1 = analyse_tracks(make_tracks("walk", D=0.02, seed=1), PIX, DT).D.median()
    d2 = analyse_tracks(make_tracks("walk", D=0.08, seed=2), PIX, DT).D.median()
    assert 3.2 < d2 / d1 < 4.8                            # expect 4x
