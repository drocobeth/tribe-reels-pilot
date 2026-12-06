# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "scikit-learn", "scipy", "pingouin", "joblib", "mpmath"]
# ///
"""EXPLORATORY (after the H6 result was seen, not a planned test): is the watch-through carry-over more than reel length?"""
import sys
from pathlib import Path
import numpy as np, pingouin as pg
HERE = Path("/Users/saadanwer/MyExperiments/tools/tribev2/study"); sys.path.insert(0, str(HERE))
import analyze as A
A.MIN_AGE_DAYS = 5
train, _, _ = A.load_table()
A.STUDY, A.OUT, A.INSIGHTS_DIR = HERE / "swap", HERE / "swap" / "results" / "reels_out", HERE / "swap" / "insights"
swap, _, _ = A.load_table()
sets = A.feature_sets(train)
swap = swap.assign(log_len=np.log(swap.length_s))
print(f"swap: length vs watch-through r={pg.corr(swap.length_s, swap.watch_through)['r'].iloc[0]:.2f}, log length r={pg.corr(swap.log_len, swap.watch_through)['r'].iloc[0]:.2f}")
print(f"Five Wise Tales lengths {train.length_s.min():.0f}-{train.length_s.max():.0f} s; swap lengths {swap.length_s.min():.0f}-{swap.length_s.max():.0f} s")
for s in ("tribe_regions", "tribe_regions_nowords", "tribe_all", "baseline+tribe"):
    d = swap.assign(pred=A.model().fit(train[sets[s]], train.watch_through).predict(swap[sets[s]]))
    r = pg.corr(d.pred, d.watch_through); sp = pg.corr(d.pred, d.watch_through, method="spearman")
    p1 = pg.partial_corr(d, x="pred", y="watch_through", covar="length_s"); p2 = pg.partial_corr(d, x="pred", y="watch_through", covar="log_len")
    print(f"{s:22s} r={r['r'].iloc[0]:.2f} (p={r['p_val'].iloc[0]:.3f}) spearman={sp['r'].iloc[0]:.2f} | length fixed r={p1['r'].iloc[0]:.2f} (p={p1['p_val'].iloc[0]:.3f}) | log length fixed r={p2['r'].iloc[0]:.2f} (p={p2['p_val'].iloc[0]:.3f}) | pred vs length r={pg.corr(d.pred, d.length_s)['r'].iloc[0]:.2f}")
    if s == "tribe_regions": print(d[["name", "length_s", "watch_through", "pred"]].round(2).to_string(index=False))
