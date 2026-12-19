from spt.config import PIPELINE
from spt.experiment import run_once


def test_end_to_end_on_simulated_movie():
    per_track, s = run_once(seed=1, peak=250, n_frames=40, **PIPELINE)
    assert s["accuracy"] > 0.85
    assert s["recovery"] > 0.85
    assert s["loc_median_px"] < 0.3
    assert s["false_track_frac"] < 0.1
