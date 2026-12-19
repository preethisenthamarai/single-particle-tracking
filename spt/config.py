"""Pipeline settings chosen on development seeds (100-119); see README 'Findings'."""
BASELINE = dict(nms=None, max_disp=5.0, max_gap=0)   # original settings (nms=None -> 4 px)
PIPELINE = dict(nms=2, max_disp=3.0, max_gap=2)      # tuned settings
