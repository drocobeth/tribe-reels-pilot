# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "scikit-learn", "scipy", "pingouin", "joblib"]
# ///
"""Deviation of 5 Dec 2026 (PLAN.md section 7): also score the 3 newest reels, 5.6-6.6 days old at the final read.

Same 61 training reels as the locked run; held-out = all 19 newer reels. analyze.py and holdout_hearing.py are unchanged:
only two settings differ. Writes results/analysis_real.json, so move the locked run's copy aside first.
  uv run study/final_with_newest.py
"""
import runpy
import sys
from math import ceil
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze as A

A.MIN_AGE_DAYS, A.HOLDOUT = 5, 0.23
n = len(A.load_table()[0])
assert n == 80 and n - ceil(A.HOLDOUT * n) == 61, f"expected 80 reels, 61 training; got {n}, {n - ceil(A.HOLDOUT * n)}"
sys.argv = ["analyze.py", "--real", "--final"]
A.main()
runpy.run_path(str(HERE / "holdout_hearing.py"))  # H5 on the same 19, through the patched settings
