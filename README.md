# Single-particle tracking pipeline, validated on simulated microscopy data

A Python pipeline that detects fluorescent spots in a movie, links them into
trajectories, and classifies each trajectory as **diffusive** (random motion) or
**directed** (motor-like, steady drift) from its mean-squared displacement (MSD).
Everything here is validated on **simulated** movies, where the true answer is known.
It has not been tested on real biological data.

## Findings

**What works.** At moderate or high signal-to-noise (SNR >= 4.5) the pipeline classifies
95-100 % of tracks correctly for movies of 20-100 frames (10 movies per condition), and
recovers 88-99 % of the simulated particles. Replacing centroid localisation with a 2-D
Gaussian fit cuts the median position error roughly in half at SNR >= 7 (0.065 px vs
0.148 px at SNR 22; 0.16 vs 0.28 px at SNR 7), with a smaller advantage at SNR 2.7
(0.40 vs 0.48 px).

**What breaks.** (1) Low SNR (2.7): with the original settings, only 50 % of particles
were recovered in 20-frame movies and tracks fragmented 2.4-fold in 100-frame movies;
the tuned settings improve this to 84 % and 1.33-fold, but accuracy there is still only 0.90-0.94.
(2) Even at high SNR, 2-5 % of tracks are misclassified, and tracks break or swap more
often as movies get longer (about 1.25 tracks per particle at 100 frames). I did not resolve either problem.

**What I found about the errors.** On 4,139 tracks from 20 development movies per condition (baseline
pipeline), 4.1 % were wrong, equally for diffusive and directed particles.
- *Short tracks give noisy alpha?* Largely **no**. Only the 8-12-frame bin was lower (0.93);
  all longer bins were 0.957-0.974. Requiring >= 30 frames raised accuracy only from 0.959 to
  0.966 while discarding 60 % of tracks.
- *Better alpha threshold?* **No.** Thresholds 1.3-1.5 all give 0.954-0.959; 1.4 is about optimal.
  Wrong tracks sit near the threshold (median alpha 1.49 for wrong diffusive, 1.26 for wrong directed).
- *What does predict errors:* **track purity** (the fraction of a track's detections that come
  from one true particle). Tracks with purity > 0.95 are 99 % correct; tracks with purity <= 0.6 are
  73 % correct; 87 % of wrong tracks have purity < 0.95, versus 25 % of all tracks.
  Impure tracks have a median of 4 identity changes along the track, and in 96 % the particle came
  within 4 px of another particle (58 % within 2 px). The PSF width is sigma = 1.5 px (FWHM about 3.5 px),
  so these are overlapping spots that the detector merges into one blob. This is the most
  likely cause, but I have not proved it.

**What I did about it.** Fixes were chosen on development seeds (100-119) and evaluated on separate
test seeds (0-9). I tried a smaller non-maximum-suppression window (so close spots are detected
separately), a tighter linking gate, gap closing, and velocity-predicted linking. On the development
seeds accuracy rose from 0.961 to 0.981, but **on the test seeds accuracy did not change**
(0.962 -> 0.959; every paired change is within noise), so I do not claim these fixes improve
accuracy at SNR >= 7. What did replicate: particle recovery rose (0.972 -> 0.988), fragmentation fell
(1.173 -> 1.117), and the low-SNR behaviour improved a lot in the sweeps. Velocity prediction did not help
(0.970 vs 0.981 on development seeds) and is off by default. Overlapping spots remain the unsolved part; ideas that
I have not tested are multi-spot fitting and flagging tracks with sudden intensity jumps.

## Pipeline
| Step | File | Method |
|---|---|---|
| Simulate | `spt/simulate.py` | Brownian and drift-plus-diffusion particles, Gaussian PSF, Poisson plus read noise |
| Detect | `spt/detect.py` | Background subtraction, Gaussian smoothing, MAD noise threshold, local maxima (suppression radius `nms`), centroid or 2-D Gaussian least-squares fit |
| Link | `spt/track.py` | Hungarian assignment between frames, distance gate `max_disp`, optional gap closing `max_gap`, optional velocity prediction |
| Analyse | `spt/analyze.py` | Time-averaged MSD (handles gaps), D from a linear fit over 4 lags, exponent alpha from a log-log fit, alpha > 1.4 means directed |
| Evaluate | `spt/evaluate.py` | Match detections and tracks to simulation truth: accuracy, recovery, fragmentation, purity, localisation error |

Tuned settings (`spt/config.py`): `nms=2, max_disp=3 px, max_gap=2`; baseline: `nms=4, max_disp=5, max_gap=0`.

## Run
```
pip install -r requirements.txt
python run_pipeline.py                # demo movie -> results/overview.png, summary.json
python -m pytest -q                   # 10 tests, incl. alpha ~ 1 for random walks, ~ 2 for drift
python sweep.py --config tuned        # SNR x length sweep, 10 seeds (~75 s); also --config baseline
python localisation_sweep.py          # centroid vs Gaussian fit (~65 s)
python error_analysis.py && python error_plots.py   # per-track error analysis (~50 s)
python fix_search.py; python gap_search.py; python predict_search.py   # dev-seed fix searches
python final_comparison.py            # cumulative ablation on test seeds (~80 s)
python run_pipeline.py --tiff my.tif --pixel-um 0.11 --dt 0.05        # own TIFF movie
```

## Results
**Demo movie (seed 0, SNR 22, 60 frames):** 30 of 32 tracks classified correctly; median D of diffusive
tracks 0.011 um^2/s (true 0.010); median net speed of directed tracks 1.005 um/s (true 1.0).
Gaussian-fit median localisation error 0.064 px (about 6 nm at 0.1 um/px). The RMSE is 0.38 px because about 5 %
of detections are outliers (overlapping particles). An earlier version of this README quoted only that RMSE as
the "precision", which was misleading.

**Error analysis** (baseline pipeline, development seeds):
![errors](results/error_analysis.png)

**Cumulative ablation on test seeds** (peaks 80 and 250, 60 frames, 20 movies; paired change = change in
accuracy vs the row above, +/- standard error):

| Step | Accuracy | Paired change | Recovery | Fragmentation |
|---|---|---|---|---|
| baseline | 0.962 | | 0.972 | 1.173 |
| + nms 2 | 0.962 | -0.001 +/- 0.008 | 0.987 | 1.133 |
| + max_disp 3 | 0.962 | +0.001 +/- 0.003 | 0.988 | 1.151 |
| + gap closing (max_gap 2) | 0.956 | -0.006 +/- 0.005 | 0.985 | 1.109 |
| + Gaussian-fit localisation | 0.959 | +0.003 +/- 0.007 | 0.988 | 1.117 |

**Localisation: centroid vs Gaussian fit** (median error in px, mean over 8 movies; the PSF is exactly Gaussian
in the simulation, which favours the Gaussian fit):

| SNR | 2.7 | 4.5 | 7.2 | 13.4 | 22.4 |
|---|---|---|---|---|---|
| centroid | 0.481 | 0.355 | 0.279 | 0.199 | 0.148 |
| Gaussian fit | 0.403 | 0.248 | 0.162 | 0.095 | 0.065 |

Both methods have 4-8 % outliers (> 1 px; highest at SNR 2.7), and the Gaussian fit does not reduce them. Detection recall is about 0.93 for SNR >= 4.5 (0.83 at SNR 2.7) for both methods.
![loc](results/localisation.png)

**SNR x movie length sweeps** (10 test movies per cell, mean and sd; recovery and fragmentation defined in `sweep.py`):

Tuned:
![tuned](results/sweep_tuned.png)

Baseline:
![baseline](results/sweep_baseline.png)

## Limitations
- Simulated data only: no photobleaching, out-of-focus light, autofluorescence, varying brightness, or
  non-Gaussian PSF. All particles have identical brightness and only two motion types exist.
- Parameters (alpha threshold, detection threshold, gates) were set by hand on simulated data.
- "Fragmentation" counts tracks per recovered particle and mixes broken tracks with identity swaps; I did not separate them.
- Only 10 movies per cell; differences smaller than about 0.02 in accuracy are within noise.
- Fitted D for directed tracks includes the drift term and is not meaningful; use speed.
