"""Particle detection with sub-pixel localisation (centroid or 2-D Gaussian fit)."""
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.optimize import curve_fit


def _gauss2d(coords, amp, x0, y0, s, offset):
    x, y = coords
    return (amp * np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / (2 * s ** 2)) + offset).ravel()


def gaussian_fit(patch, xx, yy, x_init, y_init):
    """Least-squares fit of an isotropic 2-D Gaussian + constant offset to a patch.
    Returns (x, y, mass) in the coordinates of xx/yy, or None if the fit fails."""
    p0 = [patch.max() - patch.min(), x_init, y_init, 1.5, patch.min()]
    lo = [0, xx.min(), yy.min(), 0.5, -np.inf]
    hi = [np.inf, xx.max(), yy.max(), 4.0, np.inf]
    try:
        p, _ = curve_fit(_gauss2d, (xx, yy), patch.ravel(), p0=p0, bounds=(lo, hi), maxfev=200)
    except (RuntimeError, ValueError):
        return None
    return p[1], p[2], 2 * np.pi * p[0] * p[3] ** 2


def detect_frame(img, sigma=1.5, k=5.0, win=4, refine="centroid", nms=None):
    """Detect bright blobs in one frame. Returns array of (x, y, mass).

    refine: 'centroid' (intensity-weighted centre in a disc) or 'gaussian'
    (2-D Gaussian least-squares fit initialised at the centroid).
    nms: radius (px) of the non-maximum-suppression window; two spots closer than
    this can be merged into one detection. Defaults to win.
    """
    img = img.astype(np.float64)
    bg = ndi.gaussian_filter(img, 12)
    flat = img - bg
    smooth = ndi.gaussian_filter(flat, sigma)
    # robust noise estimate of the smoothed image (median absolute deviation)
    mad = np.median(np.abs(smooth - np.median(smooth)))
    thr = np.median(smooth) + k * 1.4826 * mad
    peaks = (smooth == ndi.maximum_filter(smooth, size=2 * (win if nms is None else nms) + 1)) & (smooth > thr)
    yy, xx = np.mgrid[-win:win + 1, -win:win + 1]
    out = []
    for y0, x0 in zip(*np.nonzero(peaks)):
        if y0 < win or x0 < win or y0 >= img.shape[0] - win or x0 >= img.shape[1] - win:
            continue
        patch = flat[y0 - win:y0 + win + 1, x0 - win:x0 + win + 1]
        patch = np.clip(patch - patch.min(), 0, None)
        # restrict to a disc so neighbours / noise do not bias the centroid
        w = patch * ((xx ** 2 + yy ** 2) <= win ** 2)
        m = w.sum()
        if m <= 0:
            continue
        cx, cy = (w * xx).sum() / m, (w * yy).sum() / m
        res = (cx, cy, m)
        if refine == "gaussian":
            raw = img[y0 - win:y0 + win + 1, x0 - win:x0 + win + 1]
            fit = gaussian_fit(raw, xx.astype(float), yy.astype(float), cx, cy)
            if fit is not None:
                res = fit
        out.append((x0 + res[0], y0 + res[1], res[2]))
    return np.array(out).reshape(-1, 3)


def detect_movie(movie, **kw):
    rows = []
    for t, img in enumerate(movie):
        for x, y, m in detect_frame(img, **kw):
            rows.append((t, x, y, m))
    return pd.DataFrame(rows, columns=["frame", "x", "y", "mass"])
