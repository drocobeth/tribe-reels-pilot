# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "scikit-learn", "scipy", "pingouin", "joblib"]
# ///
"""EXPLORATORY: the Five Wise Tales reel with the most views, and what the models said about it (each reel predicted from the other 79)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path("/Users/saadanwer/MyExperiments/tools/tribev2/study"); sys.path.insert(0, str(HERE))
import analyze as A
A.MIN_AGE_DAYS, A.INSIGHTS_DIR = 5, HERE / "results" / "fwt_metrics_frozen"
d, _, _ = A.load_table(); cols = A.feature_sets(d)
d = d.assign(views=np.exp(d.log_views).round().astype(int))
for y in ("log_views", "watch_through", "avg_watch_s"):
    d[f"p_{y}"] = A.loo(d[cols["tribe_regions"]], d[y])
    d[f"b_{y}"] = A.loo(d[cols["baseline"]], d[y])
d["pred_views_tribe"], d["pred_views_base"] = np.exp(d.p_log_views).round(), np.exp(d.b_log_views).round()
for c in ("views", "pred_views_tribe", "watch_through", "p_watch_through", "avg_watch_s", "share_save_per_1k"):
    d[f"rank_{c}"] = d[c].rank(ascending=False).astype(int)
pd.set_option("display.width", 250)
print(f"80 reels | views: median {d.views.median():.0f}, mean {d.views.mean():.0f} | watch-through mean {d.watch_through.mean():.3f}, sd {d.watch_through.std():.3f}, min {d.watch_through.min():.2f}, max {d.watch_through.max():.2f}")
top = d.sort_values("views", ascending=False).head(6)
print(top[["name", "views", "pred_views_tribe", "pred_views_base", "rank_pred_views_tribe", "length_s", "avg_watch_s", "rank_avg_watch_s", "watch_through", "p_watch_through", "rank_watch_through", "rank_p_watch_through", "share_save_per_1k", "rank_share_save_per_1k"]].round(3).to_string(index=False))
