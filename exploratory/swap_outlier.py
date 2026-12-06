# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "scikit-learn", "scipy", "pingouin", "joblib"]
# ///
"""EXPLORATORY: the 14 used swapscene.ai reels by views, and what the Five Wise Tales models said (the 4 new reels are not loaded)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path("/Users/saadanwer/MyExperiments/tools/tribev2/study"); sys.path.insert(0, str(HERE))
import analyze as A
A.MIN_AGE_DAYS, A.INSIGHTS_DIR = 5, HERE / "results" / "fwt_metrics_frozen"
train, _, _ = A.load_table(); cols = A.feature_sets(train)
A.STUDY, A.OUT, A.INSIGHTS_DIR = HERE / "swap", HERE / "swap" / "results" / "reels_out", HERE / "swap" / "insights"
d, _, _ = A.load_table(); d = d[d.posted < pd.Timestamp("2026-12-01", tz="UTC")]; assert len(d) == 14
fit = lambda y: A.model().fit(train[cols["tribe_regions"]], train[y]).predict(d[cols["tribe_regions"]])
d = d.assign(views=np.exp(d.log_views).round().astype(int), pred_views=np.exp(fit("log_views")).round(), pred_wt=fit("watch_through"))
for c in ("views", "pred_views", "watch_through", "pred_wt", "share_save_per_1k"):
    d[f"rank_{c}"] = d[c].rank(ascending=False).astype(int)
pd.set_option("display.width", 250)
print(f"14 reels | views: median {d.views.median():.0f}, mean {d.views.mean():.0f}")
print(d.sort_values("views", ascending=False)[["name", "views", "pred_views", "rank_pred_views", "length_s", "avg_watch_s", "watch_through", "pred_wt", "rank_watch_through", "rank_pred_wt", "share_save_per_1k", "rank_share_save_per_1k"]].round(3).to_string(index=False))
