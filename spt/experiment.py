"""One simulate -> detect -> link -> analyse -> evaluate run, used by all experiment scripts."""
from .simulate import simulate_movie
from .detect import detect_movie
from .track import link
from .analyze import analyse_tracks
from .evaluate import evaluate, localisation_stats

BG, READ = 100.0, 5.0


def snr_of(peak):
    """SNR = peak amplitude / background noise std (Poisson + read noise)."""
    return peak / (BG + READ ** 2) ** 0.5


def run_once(seed, peak=250.0, n_frames=60, refine="centroid", max_gap=0,
             min_len=8, alpha_thr=1.4, max_disp=5.0, nms=None, predict=False):
    movie, truth = simulate_movie(n_frames=n_frames, peak=peak, seed=seed)
    det = detect_movie(movie, refine=refine, nms=nms)
    tracks = link(det, max_disp=max_disp, min_len=min_len, max_gap=max_gap, predict=predict)
    stats = analyse_tracks(tracks, alpha_thr=alpha_thr, min_len=min_len)
    per_track, summary = evaluate(tracks, stats, truth, min_len=min_len)
    summary.update({f"loc_{k}": v for k, v in localisation_stats(det, truth).items()})
    return per_track, summary
