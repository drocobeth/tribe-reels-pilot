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
df["early_voice"] = (df.speech_start_s < 1).astype(int)
print([c for c in df.columns if c.startswith(("loud_", "first_", "speech_", "words_"))])
print("early_voice ~ post_day r =", round(df.early_voice.corr(df.post_day), 3), "| by posting order (oldest first):", "".join(map(str, df.early_voice)))
A_ = "reg_Early Auditory Cortex_first3"
for c in ("loud_first3", "loud_mean", "post_day", "words_per_s"):
    if c in df: print(f"{A_} ~ {c}: r={df[A_].corr(df[c]):.3f}")
cov = [c for c in ("length_s", "speech_start_s", "loud_first3", "post_day") if c in df]
for x in (A_, "reg_Medial Temporal Cortex"):
    t = pg.partial_corr(df, x=x, y="watch_through", covar=cov)
    print(f"watch_through ~ {x} | {cov}: r={t['r'].iloc[0]:.3f} p={t['p_val'].iloc[0]:.4f}")
t = pg.partial_corr(df, x="early_voice", y="watch_through", covar=["length_s", "post_day"])
print(f"watch_through ~ early_voice | length+post_day: r={t['r'].iloc[0]:.3f} p={t['p_val'].iloc[0]:.4f}")
print(df.groupby("early_voice")[["watch_through", "avg_watch_s", "length_s"]].median().round(3).to_string())
