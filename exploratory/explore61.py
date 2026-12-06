# Exploratory, training reels only: every feature vs every outcome, raw and with length held fixed, FDR-corrected.
import sys
from datetime import datetime, timedelta, timezone
from math import ceil
import pandas as pd, pingouin as pg
sys.path.insert(0, "/Users/saadanwer/MyExperiments/tools/tribev2/study")
import analyze as A
df, _, _ = A.load_table()
man = pd.read_csv(A.STUDY / "reels_manifest.tsv", sep="\t", header=None, names=["name", "id", "ts", "link", "url"], dtype=str)
man["posted"] = pd.to_datetime(man.ts, utc=True)
old = man[man.posted <= datetime.now(timezone.utc) - timedelta(days=A.MIN_AGE_DAYS)].sort_values("posted")
df = df[df.name.isin(old.name.iloc[: len(old) - ceil(A.HOLDOUT * len(old))])].reset_index(drop=True)  # held-out never shown
sets = A.feature_sets(df)
feats = sets["baseline"] + sets["tribe_gfp"] + sets["tribe_regions"] + sets["tribe_regions_nowords"] + ["va_overall"]
print(len(df), "training reels,", len(feats), "features")
rows = []
for y in A.PRIMARY + A.SECONDARY:
    for x in feats:
        r = pg.corr(df[x], df[y])
        p = pg.partial_corr(df, x=x, y=y, covar="length_s") if x != "length_s" else r
        rows.append({"outcome": y, "feature": x, "r": r["r"].iloc[0], "p": r["p_val"].iloc[0], "r_len_fixed": p["r"].iloc[0], "p_len_fixed": p["p_val"].iloc[0]})
t = pd.DataFrame(rows)
for y, g in t.groupby("outcome", sort=False):
    g = g.copy()
    g["q_len_fixed"] = pg.multicomp(g.p_len_fixed.to_numpy(), method="fdr_bh")[1]
    print(f"\n== {y}: top 8 by |r| with length fixed (q = FDR-corrected over {len(g)} features)")
    print(g.reindex(g.r_len_fixed.abs().sort_values(ascending=False).index).head(8).round(3).to_string(index=False))
