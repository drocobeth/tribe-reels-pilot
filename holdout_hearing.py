# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "scikit-learn", "scipy", "pingouin", "joblib"]
# ///
"""H5, added 5 Dec 2026 before the final metrics read and before any look at the held-out reels (PLAN.md section 4).

One test, run once, after `analyze.py --real --final` on the same metrics: on the held-out reels (the same newest 20% that
analyze.py holds out), does TRIBE's predicted early auditory cortex response in the first 3 s (with words) go with higher
watch-through, holding length fixed? One-sided, alpha 0.05.
  uv run study/holdout_hearing.py
"""
import sys
from math import ceil
from pathlib import Path

import pingouin as pg

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as A

X, Y = "reg_Early Auditory Cortex_first3", "watch_through"
df, _, ins_name = A.load_table()
test = df.iloc[-ceil(A.HOLDOUT * len(df)):]  # the same split as analyze.main
t = pg.partial_corr(test, x=X, y=Y, covar="length_s", alternative="greater")
print(f"H5 held-out | metrics {ins_name} | n={len(test)} | r={t['r'].iloc[0]:.3f} CI95={t['CI95'].iloc[0]} p(one-sided)={t['p_val'].iloc[0]:.4f}")
print("SUPPORTED" if t["p_val"].iloc[0] < 0.05 else "NOT SUPPORTED")
