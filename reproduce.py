# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "scikit-learn", "scipy", "pingouin", "joblib", "mpmath"]
# ///
"""Re-run the paper's numbers from the public per-reel tables. No videos, predictions or Instagram access needed.

  uv run reproduce.py

Prints: the leave-one-out R2 of the 61 training reels (Table 2, without the bootstrap and permutation columns), the
held-out tables for 16 and 19 reels (Table 3), H5, the second-channel table (Table 4), H6 and the exploratory
watch-through result. It stops with an error if three headline numbers do not match the paper.
"""
import sys
from pathlib import Path

import pandas as pd
import pingouin as pg

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze as A

a = pd.read_csv(HERE / "data" / "channel_a_table.csv")  # Channel A: 80 reels, oldest first; rows 0-60 are the training reels
b = pd.read_csv(HERE / "data" / "channel_b_table.csv")  # Channel B: the 14 reels used in the paper
train, sets, outcomes = a.iloc[:61], A.feature_sets(a), A.PRIMARY + A.SECONDARY
pd.set_option("display.width", 200)

print("== Channel A, 61 training reels: leave-one-out prediction R2")
loo = pd.DataFrame([{"outcome": y, "set": s, "r2_cv": A.r2(train[y].to_numpy(float), A.loo(train[c], train[y]))}
                    for y in outcomes for s, c in sets.items()])
print(loo.round(3).to_string(index=False))

held = {}
for n in (16, 19):
    test = a.iloc[61:61 + n]
    held[n] = A.holdout_test(train, test, sets, outcomes)
    print(f"\n== Channel A, {n} held-out reels (models fitted on the 61 training reels)")
    print(held[n].round(3).to_string(index=False))
    h5 = pg.partial_corr(test, x="reg_Early Auditory Cortex_first3", y="watch_through", covar="length_s", alternative="greater")
    print(f"H5: partial r={h5['r'].iloc[0]:.3f}, one-sided p={h5['p_val'].iloc[0]:.4f}")

print("\n== Channel B, 14 reels (models fitted on all 80 Channel A reels)")
print(A.holdout_test(a, b, sets, outcomes).round(3).to_string(index=False))
cols = sets["tribe_regions"]
b = b[["length_s", "avg_watch_s", "watch_through"]].assign(pred_s=A.model().fit(a[cols], a.avg_watch_s).predict(b[cols]),
                                                              pred_wt=A.model().fit(a[cols], a.watch_through).predict(b[cols]))
res = {}
for tag, x, y in (("H6, seconds watched", "pred_s", "avg_watch_s"), ("Exploratory, watch-through", "pred_wt", "watch_through")):
    r = pg.corr(b[x], b[y], alternative="greater")
    p = pg.partial_corr(b, x=x, y=y, covar="length_s", alternative="greater")
    res[x] = r["r"].iloc[0]
    print(f"{tag}: r={res[x]:.3f} (one-sided p={r['p_val'].iloc[0]:.4f}); with length held fixed r={p['r'].iloc[0]:.3f} (one-sided p={p['p_val'].iloc[0]:.4f})")

h19 = held[19].query("outcome == 'watch_through' and set == 'tribe_regions'").r2_test.iloc[0]
assert abs(h19 - 0.119) < 0.001 and abs(res["pred_s"] + 0.159) < 0.001 and abs(res["pred_wt"] - 0.779) < 0.001, "numbers differ from the paper"
print("\nmatches the paper: held-out watch-through R2 0.119, H6a r -0.159, exploratory r 0.779")
