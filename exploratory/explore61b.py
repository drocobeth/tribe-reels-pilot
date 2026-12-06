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
print("speech_start_s: median", round(df.speech_start_s.median(), 2), "s; range", round(df.speech_start_s.min(), 2), "-", round(df.speech_start_s.max(), 2))
print("auditory_first3 ~ speech_start r =", round(df["reg_Early Auditory Cortex_first3"].corr(df.speech_start_s), 3))
for y in ("watch_through", "avg_watch_s"):
    for x in ("reg_Early Auditory Cortex_first3", "reg_Auditory Association Cortex_first3", "nw_reg_Orbital and Polar Frontal Cortex", "reg_Medial Temporal Cortex"):
        t = pg.partial_corr(df, x=x, y=y, covar=["length_s", "speech_start_s"])
        print(f"{y} ~ {x} | length+speech_start: r={t['r'].iloc[0]:.3f} p={t['p_val'].iloc[0]:.4f}")
    t = pg.partial_corr(df, x="speech_start_s", y=y, covar=["length_s", "reg_Early Auditory Cortex_first3"])
    print(f"{y} ~ speech_start | length+auditory_first3: r={t['r'].iloc[0]:.3f} p={t['p_val'].iloc[0]:.4f}")
df["speech_grp"] = pd.cut(df.speech_start_s, [-1, 0.5, 1.5, 99], labels=["<0.5s", "0.5-1.5s", ">1.5s"])
df["aud_grp"] = pd.qcut(df["reg_Early Auditory Cortex_first3"], 3, labels=["low", "mid", "high"])
for c in ("speech_grp", "aud_grp"):
    print(df.groupby(c, observed=True).watch_through.agg(["count", "median"]).round(3).to_string())
