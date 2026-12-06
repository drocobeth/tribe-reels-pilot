# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "scikit-learn", "scipy", "pingouin", "joblib", "mpmath"]
# ///
"""H7 (PLAN.md section 4), written 5 Dec 2026 before any number of a new @swapscene.ai reel was looked at: does the
watch-through carry-over seen beside H6 hold on NEW reels of that channel?

The model is fixed: TRIBE regions (with words) -> watch-through, trained on all 80 Five Wise Tales reels with their
numbers as read on 5 Dec 2026 (results/fwt_metrics_frozen). New reels: posted on or after 1 Dec 2026 (the 14 reels of
H6 were all posted earlier) and at least 5 days old at the read.

  uv run study/swap_h7.py selftest   the 14 reels already used: must give the numbers seen on 5 Dec (r 0.78; 0.62 with length fixed)
  uv run study/swap_h7.py            the test: refuses under 14 new reels, runs once, saves swap/results/h7_watch_through.txt
Before the test: the new reel list (read_metrics.py manifest), TRIBE on the new reels, then their numbers (read_metrics.py).
analyze.py is unchanged; this only points its table builder at the files.
"""
import sys
from pathlib import Path

import pandas as pd
import pingouin as pg

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze as A

SELFTEST, MIN_NEW, CUT = sys.argv[1:] == ["selftest"], 14, pd.Timestamp("2026-12-01", tz="UTC")
SAVED = HERE / "swap" / "results" / "h7_watch_through.txt"
if not SELFTEST and SAVED.exists():
    sys.exit(f"H7 was already run once: {SAVED}")

A.MIN_AGE_DAYS, A.INSIGHTS_DIR = 5, HERE / "results" / "fwt_metrics_frozen"
train, _, fwt_metrics = A.load_table()  # Five Wise Tales, all 80
assert len(train) == 80 and fwt_metrics.startswith("2026-12-05T154907"), (len(train), fwt_metrics)

A.STUDY, A.OUT, A.INSIGHTS_DIR = HERE / "swap", HERE / "swap" / "results" / "reels_out", HERE / "swap" / "insights"
swap, skipped, swap_metrics = A.load_table()
d = swap[(swap.posted < CUT) if SELFTEST else (swap.posted >= CUT)]
if not SELFTEST and len(d) < MIN_NEW:  # stop before any number is computed
    sys.exit(f"H7 needs {MIN_NEW} new reels at least 5 days old; {len(d)} so far ({len(skipped)} left out: {skipped})")

cols = A.feature_sets(train)
d = d.assign(**{k: A.model().fit(train[cols[s]], train.watch_through).predict(d[cols[s]])
                for k, s in (("pred", "tribe_regions"), ("pred_nowords", "tribe_regions_nowords"))})
a = pg.corr(d.pred, d.watch_through, alternative="greater")
b = pg.partial_corr(d, x="pred", y="watch_through", covar="length_s", alternative="greater")
out = [f"H7 {'SELFTEST on the reels H6 used' if SELFTEST else 'TEST on new reels'} | {len(d)} swapscene.ai reels ({swap_metrics}) | "
       f"model trained on {len(train)} Five Wise Tales reels ({fwt_metrics}) | left out: {skipped}"]
for tag, t in (("H7a carry-over", a), ("H7b more than length", b)):
    p = t["p_val"].iloc[0]
    out.append(f"{tag}: r={t['r'].iloc[0]:.3f} CI95={t['CI95'].iloc[0]} p(one-sided)={p:.4f} -> {'SUPPORTED' if p < 0.05 else 'NOT SUPPORTED'}")
nw = pg.partial_corr(d, x="pred_nowords", y="watch_through", covar="length_s")
out.append(f"beside (not claimed): R2 against the Five Wise Tales average {A.r2(d.watch_through, d.pred, ref=train.watch_through.mean()):.3f} | "
           f"without words r={A.corr(d.pred_nowords, d.watch_through):.3f}, with length fixed r={nw['r'].iloc[0]:.3f}")
out.append(d[["name", "length_s", "watch_through", "pred", "pred_nowords"]].round(2).to_string(index=False))
print("\n".join(out))
if SELFTEST:
    # ponytail: loose bounds, the old reels' numbers drift a little with each new read
    assert len(d) == 14 and abs(a["r"].iloc[0] - 0.78) < 0.1 and abs(b["r"].iloc[0] - 0.62) < 0.1, "selftest: not the numbers seen on 5 Dec"
    print("selftest ok")
else:
    SAVED.write_text("\n".join(out) + "\n")
    print(f"saved {SAVED}")
