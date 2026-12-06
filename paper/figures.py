# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "scikit-learn", "scipy", "pingouin", "joblib", "matplotlib", "nilearn"]
# ///
"""The paper's figures (PNG for the draft, PDF for LaTeX) in paper/figures/. No new tests: the same numbers as the tables.

  uv run study/paper/figures.py
Per-reel numbers are computed once into paper/figure_data.json (remove that file to recompute). New @swapscene.ai reels
(posted from 1 Dec 2026) are never loaded. Colours: the dataviz skill's reference palette, checked with its validator.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAPER = Path(__file__).resolve().parent
STUDY, FIG, DATA = PAPER.parent, PAPER / "figures", PAPER / "figure_data.json"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, BLUE_LIGHT, BLUE_DARK = "#257de0", "#f47230", "#84b9f3", "#1b64be"
SETS = [("context", "Context"), ("baseline", "Baseline"), ("va_score", "Heuristic score"), ("tribe_gfp", "TRIBE field power"),
        ("tribe_regions", "TRIBE regions, with words"), ("tribe_regions_nowords", "TRIBE regions, no words"),
        ("tribe_all", "All TRIBE"), ("baseline+tribe", "Baseline + all TRIBE")]


def per_reel():
    """Channel A (80 reels: length, outcomes, training or held out) and Channel B (the 14 used reels: real and predicted watch-through)."""
    import pandas as pd
    sys.path.insert(0, str(STUDY))
    import analyze as A
    A.MIN_AGE_DAYS, A.INSIGHTS_DIR = 5, STUDY / "results" / "fwt_metrics_frozen"
    a, _, _ = A.load_table()
    assert len(a) == 80
    A.STUDY, A.OUT, A.INSIGHTS_DIR = STUDY / "swap", STUDY / "swap" / "results" / "reels_out", STUDY / "swap" / "insights"
    b, _, _ = A.load_table()
    b = b[b.posted < pd.Timestamp("2026-12-01", tz="UTC")]
    assert len(b) == 14
    cols = A.feature_sets(a)
    pred = lambda s: A.model().fit(a[cols[s]], a.watch_through).predict(b[cols[s]]).round(4).tolist()  # noqa: E731
    return {"a": {"length_s": a.length_s.round(2).tolist(), "avg_watch_s": a.avg_watch_s.round(3).tolist(),
                  "watch_through": a.watch_through.round(4).tolist(), "held_out": [i >= 61 for i in range(80)]},
            "b": {"length_s": b.length_s.round(2).tolist(), "watch_through": b.watch_through.round(4).tolist(),
                  "pred_words": pred("tribe_regions"), "pred_nowords": pred("tribe_regions_nowords")}}


def style():
    plt.rcParams.update({
        "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 8, "text.color": INK,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK2, "axes.labelsize": 8,
        "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "xtick.major.size": 0, "ytick.major.size": 0, "grid.color": GRID, "grid.linewidth": 0.6,
        "legend.frameon": False, "legend.fontsize": 7.5, "savefig.facecolor": "white", "pdf.fonttype": 42})


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=220, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def dot(ax, x, y, color, marker="o", size=34, **kw):
    return ax.scatter(x, y, s=size, c=color, marker=marker, edgecolors="white", linewidths=1.1, zorder=3, **kw)  # white ring: overlapping dots stay readable


def fig_training_vs_heldout():
    """Training against held-out prediction R2 for each feature set: the gain that did not carry over."""
    run = json.loads((STUDY / "results" / "analysis_final_77reels_locked.json").read_text())
    cv = {(r["outcome"], r["set"]): r["r2_cv"] for r in run["results"]}
    ho = {(r["outcome"], r["set"]): r["r2_test"] for r in run["holdout"]}
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9), sharey=True, gridspec_kw={"wspace": 0.08})
    y = np.arange(len(SETS))[::-1]
    for ax, (outcome, title) in zip(axes, (("watch_through", "Watch-through"), ("avg_watch_s", "Seconds watched"))):
        a, b = [cv[outcome, s] for s, _ in SETS], [ho[outcome, s] for s, _ in SETS]
        ax.axvline(0, color=AXIS, lw=0.8, zorder=1)
        ax.hlines(y, a, b, color=AXIS, lw=1.6, zorder=2)
        h1, h2 = dot(ax, a, y, BLUE_LIGHT), dot(ax, b, y, BLUE_DARK)
        ax.set(title=title, xlim=(-0.56, 0.56), ylim=(-0.6, len(SETS) - 0.4), yticks=y, xticks=[-0.4, -0.2, 0, 0.2, 0.4])
        ax.set_yticklabels([n for _, n in SETS], color=INK)
        ax.grid(axis="x"); ax.spines["left"].set_visible(False)
    i = [s for s, _ in SETS].index("baseline+tribe")  # the one row the text is about
    axes[0].annotate(f"{cv['watch_through', 'baseline+tribe']:.2f}".replace("-", "−"), (cv["watch_through", "baseline+tribe"], y[i]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=7.5)
    axes[0].annotate(f"{ho['watch_through', 'baseline+tribe']:.2f}".replace("-", "−"), (ho["watch_through", "baseline+tribe"], y[i]), xytext=(-6, 0), textcoords="offset points", va="center", ha="right", fontsize=7.5)
    fig.supxlabel("Prediction R²  (0 = no better than guessing the average)", fontsize=8, color=INK2, y=-0.04)
    fig.legend([h1, h2], ["Training reels, leave-one-out (n = 61)", "Held-out reels (n = 16)"], loc="upper left", bbox_to_anchor=(0.30, 1.07), ncols=2, handletextpad=0.3, columnspacing=1.6)
    save(fig, "fig_training_vs_heldout")


def fig_length(d):
    """Channel A: seconds watched follows reel length; watch-through does not."""
    a = {k: np.array(v) for k, v in d["a"].items()}
    ho = a["held_out"].astype(bool)
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7), gridspec_kw={"wspace": 0.28})
    for ax, key, title, pct in ((axes[0], "avg_watch_s", "Seconds watched", False), (axes[1], "watch_through", "Watch-through", True)):
        v = a[key] * (100 if pct else 1)
        h1, h2 = dot(ax, a["length_s"][~ho], v[~ho], BLUE, size=20), dot(ax, a["length_s"][ho], v[ho], ORANGE, marker="D", size=17)
        r = np.corrcoef(a["length_s"], a[key])[0, 1]
        ax.text(0.04, 0.96, f"r = {r:.2f}", transform=ax.transAxes, va="top", fontsize=8)
        ax.set(title=title, xlabel="Reel length (s)", xlim=(50, 162), ylim=(0, 66) if not pct else (0, 62))
        ax.set_ylabel("Average watch time (s)" if not pct else "Average watch time ÷ length")
        if pct:
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
        ax.grid(axis="y")
    fig.legend([h1, h2], ["Training reels (n = 61)", "Held-out reels (n = 19)"], loc="upper left", bbox_to_anchor=(0.115, 1.09), ncols=2, handletextpad=0.2, columnspacing=1.6)
    save(fig, "fig_length")


def fig_channel_b(d):
    """Channel B: real watch-through against the Channel A model's prediction, with and without words."""
    import pingouin as pg, pandas as pd
    b = pd.DataFrame(d["b"])
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.15), sharey=True, gridspec_kw={"wspace": 0.2})
    for ax, key, title in ((axes[0], "pred_words", "Model with words"), (axes[1], "pred_nowords", "Model without words")):
        r = np.corrcoef(b[key], b.watch_through)[0, 1]
        pr = pg.partial_corr(b, x=key, y="watch_through", covar="length_s")["r"].iloc[0]
        ax.plot([0, 80], [0, 80], color=AXIS, lw=0.8, zorder=1)
        dot(ax, b[key] * 100, b.watch_through * 100, BLUE, size=38)
        ax.set(title=title, xlim=(0, 80), ylim=(0, 80), xticks=range(0, 81, 20), yticks=range(0, 81, 20), aspect="equal", xlabel="Predicted watch-through")
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0)); ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
        ax.grid(True)
        ax.text(0.04, 0.96, f"r = {r:.2f}\nwith length held fixed: {pr:.2f}", transform=ax.transAxes, va="top", fontsize=8, linespacing=1.5)
    axes[0].set_ylabel("Real watch-through")
    axes[0].text(73, 70.5, "perfect\nprediction", fontsize=7, color=INK2, ha="right", va="top", linespacing=1.2)
    save(fig, "fig_channel_b")


def brain_data():
    """Two cortical maps (20,484 points, left half first), cached in paper/figure_brain_data.npz: one reel at one second, and the
    mean difference between predictions with and without words over all 80 Channel A reels."""
    cache = PAPER / "figure_brain_data.npz"
    if not cache.exists():
        out = STUDY / "results" / "reels_out"
        files = sorted(out.glob("*_preds.npy"))
        assert len(files) == 80
        first = np.load(files[0])
        t = int(first.std(axis=1).argmax())  # the second with the largest spread across the cortex
        diff = np.mean([np.load(f).mean(axis=0) - np.load(str(f).replace("_preds.npy", "_preds_nowords.npy")).mean(axis=0) for f in files], axis=0)
        np.savez(cache, example=first[t], example_second=t, example_reel=files[0].name[:10], words_minus_nowords=diff)
    return np.load(cache)


def fig_brain_example():
    """Illustration only: what TRIBE predicts for one second of a reel, and where the word events change the prediction."""
    from matplotlib.colors import LinearSegmentedColormap
    from nilearn import datasets, plotting
    d, fs = brain_data(), datasets.fetch_surf_fsaverage("fsaverage5")
    cmap = LinearSegmentedColormap.from_list("blue_gray_red", [BLUE, "#efefef", "#ec4647"])  # diverging: two hues, neutral midpoint
    fig = plt.figure(figsize=(6.6, 2.35))
    panels = ((d["example"], f"One reel, one second (second {int(d['example_second'])})"), (d["words_minus_nowords"], "With words minus without words, mean of 80 reels"))
    for k, (v, title) in enumerate(panels):
        vmax = float(np.percentile(np.abs(v), 99))
        for h, hemi in enumerate(("left", "right")):
            ax = fig.add_axes([0.005 + 0.5 * k + 0.24 * h, 0.2, 0.25, 0.66], projection="3d")
            plotting.plot_surf_stat_map(fs[f"infl_{hemi}"], stat_map=v[:10242] if hemi == "left" else v[10242:], hemi=hemi, view="lateral",
                                        bg_map=fs[f"sulc_{hemi}"], bg_on_data=True, cmap=cmap, vmax=vmax, colorbar=False, axes=ax, figure=fig)
        fig.text(0.02 + 0.5 * k, 0.93, title, fontsize=9, fontweight="bold", color=INK)
        for h, hemi in enumerate(("Left", "Right")):
            fig.text(0.13 + 0.5 * k + 0.24 * h, 0.235, hemi, fontsize=7.5, color=INK2, ha="center")
        cax = fig.add_axes([0.15 + 0.5 * k, 0.12, 0.2, 0.03])
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(-vmax, vmax), cmap=cmap), cax=cax, orientation="horizontal", ticks=[-vmax, 0, vmax])
        cb.ax.set_xticklabels([f"−{vmax:.2f}", "0", f"{vmax:.2f}"]); cb.outline.set_visible(False); cb.ax.tick_params(length=0, labelsize=7.5)
        cb.set_label("Predicted response (model units)", fontsize=7.5, color=INK2)
    save(fig, "fig_brain_example")


if __name__ == "__main__":
    import matplotlib.ticker  # noqa: F401
    if not DATA.exists():
        DATA.write_text(json.dumps(per_reel(), indent=1))
    data = json.loads(DATA.read_text())
    assert len(data["a"]["length_s"]) == 80 and sum(data["a"]["held_out"]) == 19 and len(data["b"]["length_s"]) == 14
    assert abs(np.corrcoef(data["b"]["pred_words"], data["b"]["watch_through"])[0, 1] - 0.779) < 0.005, "Figure 3 must show the reported 0.78"
    style(); fig_length(data); fig_brain_example(); fig_training_vs_heldout(); fig_channel_b(data)
    print("saved", *sorted(p.name for p in FIG.iterdir()))
