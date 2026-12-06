# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "scikit-learn", "scipy", "pingouin", "joblib", "mpmath"]
# ///
"""Descriptive numbers for the paper's data tables (no new tests). New @swapscene.ai reels (posted from 1 Dec 2026) are not loaded.
  uv run study/paper/descriptives.py > study/paper/descriptives.txt"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, pingouin as pg
from scipy import stats
HERE = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(HERE))
import analyze as A
A.MIN_AGE_DAYS, A.INSIGHTS_DIR = 5, HERE / "results" / "fwt_metrics_frozen"
fwt, _, _ = A.load_table()
A.STUDY, A.OUT, A.INSIGHTS_DIR = HERE / "swap", HERE / "swap" / "results" / "reels_out", HERE / "swap" / "insights"
swap, _, _ = A.load_table(); swap = swap[swap.posted < pd.Timestamp("2026-12-01", tz="UTC")]
def row(tag, d):
    v = np.exp(d.log_views); q = lambda x: f"{x.median():.1f} [{x.min():.1f}-{x.max():.1f}]"
    return (f"{tag:28s} n={len(d):2d} | posted {d.posted.min():%d %b}-{d.posted.max():%d %b} | length s {q(d.length_s)} | views {v.median():.0f} [{v.min():.0f}-{v.max():.0f}] | "
            f"avg watch s {q(d.avg_watch_s)} | watch-through mean {d.watch_through.mean():.3f} sd {d.watch_through.std():.3f} [{d.watch_through.min():.2f}-{d.watch_through.max():.2f}] | "
            f"share+save per 1k reach (raw) median {np.expm1(d.share_save_per_1k).median():.2f} | r(length, watch-through) {A.corr(d.length_s.to_numpy(), d.watch_through.to_numpy()):.2f} | r(length, avg watch s) {A.corr(d.length_s.to_numpy(), d.avg_watch_s.to_numpy()):.2f} | "
            f"voice in first second: {(d.speech_start_s < 1).sum()} of {len(d)}, words/s median {d.words_per_s.median():.2f}")
for tag, d in (("FWT all", fwt), ("FWT training (first 61)", fwt.iloc[:61]), ("FWT held out 16 (locked)", fwt.iloc[61:77]), ("FWT held out 19", fwt.iloc[61:]), ("swapscene.ai 14", swap)):
    print(row(tag, d))
tr = fwt.iloc[:61]
print(f"FWT training: watch-through, voice in first second {tr[tr.speech_start_s < 1].watch_through.mean():.3f} (n={(tr.speech_start_s < 1).sum()}) vs later {tr[tr.speech_start_s >= 1].watch_through.mean():.3f} (n={(tr.speech_start_s >= 1).sum()})")
c = [k for k in fwt.columns if k.startswith("reg_")]; print(f"region features: {len(c)} ({len(c)//2} regions x whole reel and first 3 s)")
t = 0.779 * np.sqrt(12) / np.sqrt(1 - 0.779**2); p = 2 * stats.t.sf(t, 12); print(f"r=0.779, n=14: t={t:.2f}, two-sided p={p:.5f}, x32 = {min(1, p * 32):.3f}")
h5 = pg.partial_corr(tr, x="reg_Early Auditory Cortex_first3", y="watch_through", covar="length_s")
print(f"H5 in the 61 training reels: partial r={h5['r'].iloc[0]:.3f} p={h5['p_val'].iloc[0]:.5f}")
