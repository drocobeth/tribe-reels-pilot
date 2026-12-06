# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "scikit-learn", "scipy", "pingouin", "joblib"]
# ///
"""The study's analysis (PLAN.md): do TRIBE v2's predicted brain responses forecast how our Instagram reels perform?

SHUFFLED by default: the reels' metric rows are permuted, so the method can be built and checked without seeing real
results. `--freeze` records this file's hash; `--real` runs on the real metrics only while the hash still matches, so
nothing changes after the first real look. `--final` also scores the held-out newest 20% of reels: run it once, last.

  uv run study/analyze.py                  shuffled run on the reels finished so far
  uv run study/analyze.py selftest         synthetic reels with a planted effect; the method must find it (and no more)
  uv run study/analyze.py --freeze         lock the method
  uv run study/analyze.py --real [--final]
"""
import hashlib
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pingouin as pg
from joblib import Parallel, delayed
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

STUDY = Path(__file__).resolve().parent
OUT = STUDY / "results" / "reels_out"
INSIGHTS_DIR = Path("/Users/saadanwer/MyExperiments/content-creation/folk-reels/insights/api")
FROZEN = STUDY / "FROZEN.sha256"
HOLDOUT, MIN_AGE_DAYS, N_BOOT, N_PERM, EQUIV_R = 0.2, 7, 2000, 500, 0.14
ALPHAS = np.logspace(-2, 5, 30)
PRIMARY, SECONDARY = ["watch_through", "share_save_per_1k"], ["avg_watch_s", "log_views"]
# Pre-registered comparisons: (hypothesis, set A, set B); A must beat B.
COMPARE = [("H1", "tribe_all", "baseline"), ("H1", "baseline+tribe", "baseline"),
           ("H3", "tribe_all", "va_score"), ("H4", "tribe_regions", "tribe_regions_nowords")]


# ---------- features ----------
def gfp_feats(P):
    """Global field power (spread of the predicted response across the brain, per second) and its shape."""
    g = P.std(axis=1)
    T, z = len(g), (g - g.mean()) / (g.std() + 1e-9)
    dips = np.sum((z[1:-1] < z[:-2]) & (z[1:-1] < z[2:]) & (z[1:-1] < -1))
    return {"gfp_mean": g.mean(), "gfp_first3": g[:3].mean(), "gfp_end3": g[-3:].mean(),
            "gfp_slope": np.polyfit(np.arange(T) / T, g, 1)[0], "gfp_dips_per_min": dips / T * 60}


def region_feats(P, masks, tag):
    """Mean predicted response per brain region: over the whole reel and over its first 3 seconds."""
    out = {}
    for name, m in masks.items():
        r = P[:, m].mean(axis=1)
        out[f"{tag}reg_{name}"], out[f"{tag}reg_{name}_first3"] = r.mean(), r[:3].mean()
    return out


def va_feats(P):
    """tribeV2_ViralAnalyser's five scores and overall score (its review_engine formulas, commit d5654b9).
    Fed the no-words predictions, as the analyser runs by default."""
    # WITHHELD FROM THE PUBLIC COPY: the analyser's repository grants no licence, so this re-implementation of its
    # formulas (11 lines) is not published. The scores it gave every reel are the va_* columns of data/*_table.csv.
    # Nothing else in this file differs from the frozen analysis (see README.md).
    raise NotImplementedError("va_feats is withheld from the public copy; its outputs are in data/*_table.csv")


def per_second(t, v, length):
    sec = np.clip(t.astype(int), 0, int(np.ceil(length)) - 1)
    return np.bincount(sec, v) / np.maximum(np.bincount(sec), 1)


def baseline_feats(b, events, length):
    loud = per_second(b["loud"][:, 0], np.maximum(b["loud"][:, 1], -70), length)  # silence reads -120 LUFS; floor it
    motion = per_second(np.arange(1, len(b["motion"]) + 1) / 10, b["motion"], length)
    words = events[events.type == "Word"]
    slope = lambda x: np.polyfit(np.arange(len(x)) / len(x), x, 1)[0]  # noqa: E731
    return {"loud_mean": loud.mean(), "loud_first3": loud[:3].mean(), "loud_slope": slope(loud),
            "motion_mean": motion.mean(), "motion_first3": motion[:3].mean(), "motion_slope": slope(motion),
            "cuts_per_min": len(b["cuts"]) / length * 60, "first_brightness": float(b["brightness"]),
            "speech_start_s": words.start.min() if len(words) else length, "words_per_s": len(words) / length}


def reel_feats(P, Pnw, masks):
    return {**gfp_feats(P), **region_feats(P, masks, ""), **region_feats(Pnw, masks, "nw_"), **va_feats(Pnw)}


def feature_sets(df):
    c = list(df.columns)
    ctx = ["length_s", "post_day", "hour_sin", "hour_cos"]
    base = ctx + [k for k in c if k.startswith(("loud_", "motion_", "cuts_", "first_", "speech_", "words_"))]
    gfp, reg = [k for k in c if k.startswith("gfp_")], [k for k in c if k.startswith("reg_")]
    return {"context": ctx, "baseline": base, "va_score": ["va_overall"], "tribe_gfp": gfp, "tribe_regions": reg,
            "tribe_regions_nowords": [k for k in c if k.startswith("nw_reg_")], "tribe_all": gfp + reg,
            "baseline+tribe": base + gfp + reg}


# ---------- data ----------
def load_table():
    ins_path = max(INSIGHTS_DIR.glob("*-reels-media-and-insights-raw.json"))
    read_at = datetime.strptime(ins_path.name[:17], "%Y-%m-%dT%H%M%S")
    ins = json.loads(ins_path.read_text())["insights"]
    reg = np.load(OUT / "hcp_regions.npz")
    masks = {n: reg["labels"] == n for n in reg["names"] if n != "???"}  # "???" = the medial wall, no cortex
    man = pd.read_csv(STUDY / "reels_manifest.tsv", sep="\t", header=None, names=["name", "id", "ts", "link", "url"], dtype=str)
    first_post = pd.to_datetime(man.ts, utc=True).min()
    rows, skipped = [], []
    for r in man.itertuples():
        f = {k: OUT / f"{r.name}{s}" for k, s in [("p", "_preds.npy"), ("nw", "_preds_nowords.npy"), ("ev", "_events.csv")]}
        f["b"] = OUT / "baselines" / f"{r.name}_baselines.npz"
        posted = pd.to_datetime(r.ts, utc=True)
        if not all(p.exists() for p in f.values()):
            skipped.append((r.name, "not processed yet")); continue
        if read_at - posted.tz_localize(None) < timedelta(days=MIN_AGE_DAYS):
            skipped.append((r.name, f"metrics read under {MIN_AGE_DAYS} days after posting")); continue
        m = {d["name"]: d["values"][0]["value"] for d in ins[r.id]["data"]}
        ev = pd.read_csv(f["ev"])
        length = float((ev.start + ev.duration)[ev.type == "Video"].max())  # TRIBE may split a long reel into chunks
        hour = (posted + timedelta(hours=5, minutes=30)).hour + posted.minute / 60  # IST
        avg_watch = m["ig_reels_avg_watch_time"] / 1000
        rows.append({"name": r.name, "posted": posted, "length_s": length, "post_day": (posted - first_post).days,
                     "hour_sin": np.sin(2 * np.pi * hour / 24), "hour_cos": np.cos(2 * np.pi * hour / 24),
                     "avg_watch_s": avg_watch, "watch_through": avg_watch / length,
                     "share_save_per_1k": np.log1p((m["shares"] + m["saved"]) / m["reach"] * 1000), "log_views": np.log(m["views"]),
                     **baseline_feats(np.load(f["b"]), ev, length), **reel_feats(np.load(f["p"]), np.load(f["nw"]), masks)})
    return pd.DataFrame(rows).sort_values("posted").reset_index(drop=True), skipped, ins_path.name


# ---------- statistics ----------
def model():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS))  # alpha chosen inside each training fold only


def loo(X, y):
    return cross_val_predict(model(), X, y, cv=LeaveOneOut())


def corr(a, b):
    return np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else np.nan


def r2(y, p, ref=None):
    """Prediction R²: 1 - error of the predictions / error of always guessing the average (0 = no better than average).
    Scored on leave-one-out predictions, not their correlation: a model with no signal falls back to the average of
    the other reels, which is perfectly anti-correlated with the left-out reel (r = -1) but correctly scores R² ≈ 0."""
    return 1 - np.sum((y - p) ** 2) / np.sum((y - (y.mean() if ref is None else ref)) ** 2)


def perm_r2(X, y, seed):
    """One draw of the null: the same LOO model on outcomes shuffled across reels."""
    yp = np.random.default_rng(seed).permutation(y)
    return r2(yp, loo(X, yp))


def evaluate(df, sets, outcomes, n_perm=N_PERM, seed=0):
    rng = np.random.default_rng(seed)
    n = len(df)
    boot = rng.integers(0, n, (N_BOOT, n))
    res, preds = [], {}
    for y_name in outcomes:
        y = df[y_name].to_numpy(float)
        for s_name, cols in sets.items():
            X = df[cols].to_numpy(float)
            p = preds[y_name, s_name] = loo(X, y)
            score = r2(y, p)
            null = Parallel(n_jobs=-1)(delayed(perm_r2)(X, y, s) for s in rng.integers(0, 2**31, n_perm))
            lo, hi = np.nanpercentile([r2(y[i], p[i]) for i in boot], [2.5, 97.5])
            res.append({"outcome": y_name, "set": s_name, "n": n, "n_features": len(cols), "r2_cv": score, "ci_lo": lo, "ci_hi": hi,
                        "perm_p": (1 + np.sum(np.array(null) >= score)) / (1 + n_perm)})
    comp = []
    for y_name in outcomes:
        y = df[y_name].to_numpy(float)
        for h, a, b in COMPARE:
            if (y_name, a) in preds and (y_name, b) in preds:
                pa, pb = preds[y_name, a], preds[y_name, b]
                d = [r2(y[i], pa[i]) - r2(y[i], pb[i]) for i in boot]
                comp.append({"hypothesis": h, "outcome": y_name, "a": a, "b": b, "r2_diff": r2(y, pa) - r2(y, pb),
                             "ci_lo": np.nanpercentile(d, 2.5), "ci_hi": np.nanpercentile(d, 97.5)})
    return pd.DataFrame(res), pd.DataFrame(comp)


def univariate(df, outcomes, feats=("va_overall", "gfp_mean", "gfp_first3")):
    """Three pre-set single scores against each outcome, as Sahu & Pandey reported TRIBE: plain correlation, its 95%
    interval, Bayes factor for no effect (BF01) and an equivalence test (90% interval inside ±0.14 = 'no effect')."""
    out = []
    for y_name in outcomes:
        for f in feats:
            t = pg.corr(df[f], df[y_name])
            lo90, hi90 = pg.compute_esci(stat=t["r"].iloc[0], nx=len(df), ny=len(df), confidence=0.90)
            out.append({"outcome": y_name, "score": f, "n": len(df), "r": t["r"].iloc[0], "ci95": t["CI95"].iloc[0],
                        "p": t["p_val"].iloc[0], "bf01": 1 / float(t["BF10"].iloc[0]), "equivalent_to_null": bool(-EQUIV_R < lo90 and hi90 < EQUIV_R)})
    return pd.DataFrame(out)


def holdout_test(train, test, sets, outcomes):
    out = []
    for y_name in outcomes:
        y = test[y_name].to_numpy(float)
        for s_name, cols in sets.items():
            p = model().fit(train[cols], train[y_name]).predict(test[cols])
            out.append({"outcome": y_name, "set": s_name, "n_test": len(test), "r_test": corr(p, y),
                        "r2_test": r2(y, p, ref=train[y_name].mean())})  # vs guessing the training average
    return pd.DataFrame(out)


# ---------- self-test ----------
def selftest():
    """80 synthetic reels: region r3 is more active in reels with a hidden 'engaging' trait that drives watch-through.
    The method must find it (R² > 0.3, p < 0.05), find nothing in an outcome with no signal, and lose it when shuffled.
    Also checks va_feats against the analyser's own scores for our eagle reel (overall 47)."""
    rng = np.random.default_rng(1)
    V, n = 20484, 80
    labels = np.array([f"r{i % 22}" for i in range(V)])
    masks = {k: labels == k for k in sorted(set(labels))}
    trait, rows = rng.normal(size=n), []
    for i in range(n):
        T = int(rng.integers(60, 150))
        Pnw = rng.normal(0, 0.1, (T, V)).astype(np.float32)
        P = Pnw.copy()
        P[:, masks["r3"]] += 0.03 * trait[i]  # the planted signal exists only with words
        rows.append({"length_s": T, "post_day": i, "hour_sin": rng.normal(), "hour_cos": rng.normal(), "loud_mean": rng.normal(),
                     "watch_through": 0.4 + 0.1 * trait[i] + 0.05 * rng.normal(), "share_save_per_1k": rng.normal(),
                     **reel_feats(P, Pnw, masks)})
    df = pd.DataFrame(rows)
    sets = {k: v for k, v in feature_sets(df).items() if k in ("baseline", "tribe_regions", "tribe_regions_nowords")}
    res, comp = evaluate(df, sets, ["watch_through", "share_save_per_1k"], n_perm=100)
    get = lambda f, o, s: f[(f.outcome == o) & (f.set == s)].iloc[0]  # noqa: E731
    found = get(res, "watch_through", "tribe_regions")
    assert found.r2_cv > 0.3 and found.perm_p < 0.05, found
    for o, s in [("share_save_per_1k", "tribe_regions"), ("watch_through", "baseline")]:  # no signal: near 0, not significant
        g = get(res, o, s)
        assert -0.3 < g.r2_cv < 0.1 and g.perm_p > 0.05, (o, s, g)
    # The trap this scoring avoids: a feature with no information makes LOO predict the other reels' average, which
    # correlates -1 with the truth; R² must call it ~0.
    y0 = df.share_save_per_1k.to_numpy()
    p0 = loo(np.ones((n, 1)), y0)
    assert corr(p0, y0) < -0.99 and -0.1 < r2(y0, p0) <= 0, (corr(p0, y0), r2(y0, p0))
    h4 = comp[(comp.outcome == "watch_through") & (comp.hypothesis == "H4")].iloc[0]
    assert h4.ci_lo > 0, "with-words should beat no-words here"
    shuf = df.copy()
    shuf[["watch_through", "share_save_per_1k"]] = df[["watch_through", "share_save_per_1k"]].to_numpy()[rng.permutation(n)]
    assert get(evaluate(shuf, {"tribe_regions": sets["tribe_regions"]}, ["watch_through"], n_perm=20)[0], "watch_through", "tribe_regions").r2_cv < 0.1
    u = univariate(df, ["share_save_per_1k"])
    assert len(u) == 3 and u.bf01.notna().all(), u
    eagle = STUDY.parent / "pod-viral" / "out"
    if (eagle / "eagle_preds.npy").exists():
        va, ref = va_feats(np.load(eagle / "eagle_preds.npy")), json.loads((eagle / "eagle_review.json").read_text())
        names = {"early_response": "early", "sustain": "sustain", "transition": "transition", "stability": "stability", "density": "density"}
        assert va["va_overall"] == ref["overall_score"], (va, ref["overall_score"])
        assert all(va[f"va_{names[m['key']]}"] == m["score"] for m in ref["metrics"]), (va, ref["metrics"])
    print(f"selftest ok: planted R² = {found.r2_cv:.2f} (p = {found.perm_p:.3f}); null outcome, baseline and shuffled near 0; "
          f"H4 diff {h4.r2_diff:.2f}; ViralAnalyser scores match the eagle reel")


# ---------- main ----------
def main():
    args = sys.argv[1:]
    if "selftest" in args:
        return selftest()
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if "--freeze" in args:
        FROZEN.write_text(digest + "\n")
        return print("frozen:", digest)
    real = "--real" in args
    if real and (not FROZEN.exists() or FROZEN.read_text().strip() != digest):
        sys.exit("refusing --real: the analysis is not frozen, or changed since --freeze")
    df, skipped, ins_name = load_table()
    outcomes = PRIMARY + SECONDARY
    if not real:  # whole metric rows move together between reels, so the shuffled data look real but carry no link
        df[outcomes] = df[outcomes].to_numpy()[np.random.default_rng(0).permutation(len(df))]
    n_test = int(np.ceil(HOLDOUT * len(df)))
    train, test = df.iloc[:-n_test], df.iloc[-n_test:]
    mode = "REAL" if real else "SHUFFLED (not real results)"
    print(f"{mode} | metrics {ins_name} | {len(df)} reels usable: {len(train)} train, {len(test)} held out (newest) | {len(skipped)} skipped")
    if len(train) < 8:  # too few for any statistic: show the reels side by side, nothing more (TRIBE runs oldest
        # first, so these early reels are all training reels in the end; the real held-out newest 20% never show here)
        print(df[["name", "length_s", "va_overall", "gfp_mean", "gfp_first3", *PRIMARY, "avg_watch_s"]].round(3).to_string(index=False))
        return print(f"only {len(train)} training reels: per-reel table only; statistics start at 8")
    sets = feature_sets(df)
    res, comp = evaluate(train, sets, outcomes)
    uni = univariate(train, outcomes)
    tag = "real" if real else "shuffled"
    report = {"mode": mode, "metrics_file": ins_name, "hash": digest, "n_train": len(train), "n_test": len(test), "skipped": skipped,
              "results": res.to_dict("records"), "comparisons": comp.to_dict("records"), "single_scores": uni.to_dict("records")}
    if real and "--final" in args:
        report["holdout"] = holdout_test(train, test, sets, outcomes).to_dict("records")
    (STUDY / "results" / f"analysis_{tag}.json").write_text(json.dumps(report, indent=1, default=str))
    pd.set_option("display.width", 200)
    for t in (res, comp, uni):
        print(t.round(3).to_string(index=False), "\n")
    if "holdout" in report:
        print(pd.DataFrame(report["holdout"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
