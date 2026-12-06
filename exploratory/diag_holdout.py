# After the held-out look: why do the simple measures score below zero on watch-through?
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/Users/saadanwer/MyExperiments/tools/tribev2/study")
import analyze as A
A.MIN_AGE_DAYS = 5
df, _, _ = A.load_table()
train, test = df.iloc[:61], df.iloc[61:]
sets = A.feature_sets(df)
print("watch_through  train mean %.3f sd %.3f | held-out mean %.3f sd %.3f" % (train.watch_through.mean(), train.watch_through.std(), test.watch_through.mean(), test.watch_through.std()))
print("training reels with voice at once (the newer style): mean %.3f, n=%d" % (train[train.speech_start_s < 1].watch_through.mean(), (train.speech_start_s < 1).sum()))
print("held-out: voice at once in %d of %d; length mean %.0f s (train %.0f s)" % ((test.speech_start_s < 1).sum(), len(test), test.length_s.mean(), train.length_s.mean()))
for s in ("context", "baseline", "tribe_regions", "baseline+tribe"):
    p = A.model().fit(train[sets[s]], train.watch_through).predict(test[sets[s]])
    print(f"{s:15s} mean prediction {p.mean():.3f} (actual {test.watch_through.mean():.3f}); error if the level is corrected: R2 = {1 - ((test.watch_through - p - (test.watch_through - p).mean())**2).sum() / ((test.watch_through - test.watch_through.mean())**2).sum():.3f}")
print(test[["name", "length_s", "watch_through", "avg_watch_s"]].round(3).to_string(index=False))
