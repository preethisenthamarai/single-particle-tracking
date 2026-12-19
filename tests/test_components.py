import numpy as np
import pandas as pd
from spt.detect import detect_frame
from spt.track import link


def render(x, y, size=40, sigma=1.5, amp=200.0, bg=100.0):
    yy, xx = np.mgrid[0:size, 0:size]
    return (bg + amp * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2))).astype(np.float32)


def test_gaussian_fit_recovers_subpixel_position():
    img = render(20.37, 18.81)
    for method, tol in (("gaussian", 0.02), ("centroid", 0.15)):
        (x, y, _), = detect_frame(img, refine=method, k=3.0)
        assert abs(x - 20.37) < tol and abs(y - 18.81) < tol, method


def test_gaussian_fit_beats_centroid_on_average():
    rng = np.random.default_rng(0)
    err = {"centroid": [], "gaussian": []}
    for _ in range(20):
        x, y = rng.uniform(15, 25, 2)
        img = rng.poisson(render(x, y)).astype(np.float32)
        for m in err:
            d = detect_frame(img, refine=m, k=3.0)
            if len(d) == 1:
                err[m].append(np.hypot(d[0, 0] - x, d[0, 1] - y))
    assert np.median(err["gaussian"]) < np.median(err["centroid"])


def _moving_spot(missing=()):
    rows = [(f, 10 + 1.0 * f, 20.0) for f in range(30) if f not in missing]
    return pd.DataFrame(rows, columns=["frame", "x", "y"])


def test_link_without_gap_closing_breaks_track():
    tr = link(_moving_spot(missing=(10, 11)), max_disp=3.0, min_len=5, max_gap=0)
    assert tr.track.nunique() == 2


def test_link_with_gap_closing_keeps_one_track():
    tr = link(_moving_spot(missing=(10, 11)), max_disp=3.0, min_len=5, max_gap=2)
    assert tr.track.nunique() == 1 and len(tr) == 28
