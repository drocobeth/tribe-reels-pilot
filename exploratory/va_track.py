# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "scikit-learn", "scipy", "pingouin", "joblib"]
# ///
"""Exploratory: how the ViralAnalyser score's link to watch-through moves as reels are added (oldest first).

Uses the frozen analyze.py unchanged. Never shows the held-out newest 20%: they are fixed from today's date, and a later
metrics re-read only moves the held-out set to newer reels, never onto ones shown here.
  uv run study/va_track.py
"""
import sys
from datetime import datetime, timedelta, timezone
from math import ceil

import pandas as pd
import pingouin as pg

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import analyze as A

man = pd.read_csv(A.STUDY / "reels_manifest.tsv", sep="\t", header=None, names=["name", "id", "ts", "link", "url"], dtype=str)
man["posted"] = pd.to_datetime(man.ts, utc=True)
old = man[man.posted <= datetime.now(timezone.utc) - timedelta(days=A.MIN_AGE_DAYS)].sort_values("posted")
train_names = set(old.name.iloc[: len(old) - ceil(A.HOLDOUT * len(old))])
df, _, _ = A.load_table()
df = df[df.name.isin(train_names)].reset_index(drop=True)  # already sorted oldest first
rows = []
for n in [*range(10, len(df), 5), len(df)]:
    d = df.iloc[:n]
    t, p = pg.corr(d.va_overall, d.watch_through), pg.partial_corr(d, x="va_overall", y="watch_through", covar="length_s")
    rows.append({"reels": n, "r": t["r"].iloc[0], "ci95": t["CI95"].iloc[0], "p": t["p_val"].iloc[0],
                 "rank_r": pg.corr(d.va_overall, d.watch_through, method="spearman")["r"].iloc[0],  # one outlier reel can't carry it
                 "evidence_for": float(t["BF10"].iloc[0]), "r_length_fixed": p["r"].iloc[0], "p_length_fixed": p["p_val"].iloc[0]})
print(f"training reels done: {len(df)} of {len(train_names)} (newest {len(man) - len(train_names)} never shown: held-out 20% + reels under 7 days old)")
print(pd.DataFrame(rows).round(3).to_string(index=False))
