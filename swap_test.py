# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "scikit-learn", "scipy", "pingouin", "joblib"]
# ///
"""H6 (PLAN.md section 4), written 5 Dec 2026 before reading any swapscene.ai results: do models trained on Five Wise
Tales predict the reels of a second channel (@swapscene.ai)? Trained on all 80 Five Wise Tales reels (their held-out
reels are spent, so they join the training set); the 61-reel models are printed beside as a check.

Run once, after the swapscene.ai reels went through TRIBE and their numbers were read (read_metrics.py):
  uv run study/swap_test.py
analyze.py is unchanged; this only points its table builder at the second channel's files.
"""
import sys
from pathlib import Path

import pandas as pd
import pingouin as pg

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze as A

A.MIN_AGE_DAYS = 5  # both channels: reels at least 5 days old at the read
train, _, fwt_metrics = A.load_table()  # Five Wise Tales, oldest first
assert len(train) == 80, f"expected all 80 Five Wise Tales reels, got {len(train)}"

A.STUDY, A.OUT, A.INSIGHTS_DIR = HERE / "swap", HERE / "swap" / "results" / "reels_out", HERE / "swap" / "insights"
swap, skipped, swap_metrics = A.load_table()
print(f"H6 | trained on {len(train)} Five Wise Tales reels ({fwt_metrics}) | swapscene.ai: {len(swap)} reels ({swap_metrics}), {len(skipped)} left out: {skipped}")

sets, outcomes = A.feature_sets(train), A.PRIMARY + A.SECONDARY
pd.set_option("display.width", 200)
for tag, tr in (("trained on all 80 (the test)", train), ("trained on the first 61 (check)", train.iloc[:61])):
    print(f"\n== {tag}; r2_test is against the Five Wise Tales average")
    print(A.holdout_test(tr, swap, sets, outcomes).round(3).to_string(index=False))

swap = swap.assign(pred=A.model().fit(train[sets["tribe_regions"]], train.avg_watch_s).predict(swap[sets["tribe_regions"]]))
a = pg.corr(swap.pred, swap.avg_watch_s, alternative="greater")
b = pg.partial_corr(swap, x="pred", y="avg_watch_s", covar="length_s", alternative="greater")
for tag, t in (("H6a carry-over", a), ("H6b more than length", b)):
    p = t["p_val"].iloc[0]
    print(f"{tag}: r={t['r'].iloc[0]:.3f} CI95={t['CI95'].iloc[0]} p(one-sided)={p:.4f} -> {'SUPPORTED' if p < 0.05 else 'NOT SUPPORTED'}")
print(swap[["name", "length_s", "avg_watch_s", "pred", "watch_through"]].round(2).to_string(index=False))
