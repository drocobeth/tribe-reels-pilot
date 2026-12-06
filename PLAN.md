# Study plan: do simulated brain responses predict how short story reels perform on Instagram?

Working title: *In-silico brain responses and short-form video performance: a within-channel test of TRIBE v2 on Instagram Reels.*

## 1. The question
Can Meta's TRIBE v2, which predicts an average person's fMRI brain response to a video from its picture, sound and words, tell which of our reels hold attention and get shared? And can a small model trained on our own reels' real results do better than TRIBE's raw signal, than the free tribeV2_ViralAnalyser score, and than simple measures like loudness and motion?

## 2. What is already known
- **Real brain scans can forecast popularity (neuroforecasting).** In Tong et al. (PNAS 2020), 36 people were scanned watching YouTube videos; group brain activity in the first seconds forecast views per day, while self-reports did not. Earlier work predicted music sales, ads, crowdfunding and news sharing (Knutson & Genevsky 2018 review); the forecasting parts are mostly emotional responses (Genevsky, Tong & Knutson 2025).
- **Simulated brains, one test, negative.** Sahu & Pandey (arXiv 2607.01400, July 2026) ran TRIBE on 48 YouTube videos against "most replayed" curves. No effect once time position was controlled (partial r = +0.058, 95% CI −0.04 to 0.15), not above loudness and motion baselines; a trained probe's r = 0.47 collapsed to a position artifact. Equivalence test excluded effects above r = 0.14.

## 3. What is new here
1. **Short-form Instagram Reels** with real platform numbers (watch time, shares, saves, reach), not YouTube replay curves.
2. **One channel, one style** (Five Wise Tales folk-tale films: same narration voice, length band 65–102 s, same posting account), which removes the genre and format differences that confound mixed sets.
3. **Words on vs off**: TRIBE run with and without word events on every reel (on the first test film the two prediction sets correlate only 0.87, so narration adds its own signal).
4. **A small supervised model on our own outcomes**, compared head to head with TRIBE's raw signal, the ViralAnalyser score and simple baselines.

## 4. Hypotheses (fixed before looking at outcomes)
- **H1, whole reel:** TRIBE summary features predict average watch time and share+save rate across reels beyond the baselines (section 6).
- **H2, within reel:** dips in TRIBE's predicted response line up with drops in the retention curve beyond what time position explains.
- **H3, our model:** a small regularised model on TRIBE outputs (or on the raw encoder features) beats the baselines and the ViralAnalyser score in leave-one-reel-out tests.
- **H4, words:** predictions with words beat predictions without words.
- **H5, opening sound (added 5 Dec 2026, from the 61 training reels only, before the final metrics read and before any look at the held-out reels):** TRIBE's predicted early auditory cortex response in the first 3 s (with words) goes with higher watch-through, holding length fixed. In the training reels: partial r = 0.58, still 0.41 with voice start, opening loudness and posting day also held fixed; found by searching 108 features (FDR q < 0.001). Tested once on the held-out reels with `study/holdout_hearing.py` (sha256 starts 65dca2c79d7921c1): partial correlation, one-sided, α = 0.05; ~16 held-out reels give about even odds of detecting r ≈ 0.4.
- **H6, a second channel (added 5 Dec 2026, after the Five Wise Tales held-out results and before reading any @swapscene.ai results; one reel's view count was seen while checking access):** models trained on all 80 Five Wise Tales reels (their held-out reels are spent, so they join the training set: owner's suggestion, also before any @swapscene.ai result was read; the 61-reel models are printed beside as a check), with the locked features and model unchanged, are applied to the reels of @swapscene.ai (AI film episodes and clips; 18 reels on 5 Dec, 14 of them old enough; same owner). Reels at least 5 days old at the read count. (a) Carry-over: the TRIBE regions model's predicted seconds watched correlates with the real seconds watched (one-sided, α = 0.05). (b) More than length: the same with reel length held fixed (partial correlation, one-sided, α = 0.05). All eight feature sets and four outcomes are reported beside these, as correlations and as R² against the Five Wise Tales training average; no other test is claimed. Script: `study/swap_test.py` (sha256 starts 8cd58c86536cdf57), run once. About 15 reels detect a correlation of 0.6 about three times in four.
- **H7, watch-through on new reels of the second channel (added 5 Dec 2026, after the H6 results and before any number of a new @swapscene.ai reel was looked at):** beside H6, the TRIBE regions model (with words) predicted watch-through on the 14 @swapscene.ai reels: r = 0.78, and 0.62 with length held fixed (exploratory: the best of 32 printed numbers, the length check made after seeing it). H7 tests this on new reels only: reels posted on or after 1 Dec 2026 (the 14 of H6 were all posted earlier) and at least 5 days old at the read. The model is fixed: TRIBE regions with words → watch-through, trained on all 80 Five Wise Tales reels with their numbers as read on 5 Dec 2026 (`results/fwt_metrics_frozen`). (a) Carry-over: predicted watch-through correlates with real watch-through (one-sided, α = 0.05). (b) More than length: the same with reel length held fixed (partial correlation, one-sided, α = 0.05). Reported beside, not claimed: R² against the Five Wise Tales average, and the model without words. Script: `study/swap_h7.py` (sha256 starts ad297fc0128ffc15): it refuses to run with fewer than 14 new reels and refuses a second run; its `selftest` gives the 5 Dec numbers on the 14 used reels. 14 reels, the size of the first set, detect a true correlation of 0.5 a little over half the time and 0.6 about 7 times in 10; a miss with 14 reels is therefore weak evidence against the effect. The 4 reels posted 3–5 Dec count as new: their first-days numbers are in the raw file of 5 Dec, and the table builder left them out, so they were not looked at (apart from the one view count noted under H6).
A clean null on any of these is a result and gets reported.

## 5. Data
**Reels.** Phase 1: all 80 reels posted on our Instagram account, downloaded as posted (`reels_manifest.tsv`), running through TRIBE now. Phase 2: partner channels with bigger audiences (3–5 accounts, ~80–100 similar story reels each) for power and a test across channels.
**Inclusion.** Posted on Instagram; metrics read at least 7 days after posting (almost all views arrive in the first 24 h); the exact posted file (or the identical local render).
**Outcomes per reel** (from Meta Business Suite / Instagram Insights, saved raw before any analysis):
- views, reach, average watch time, watch-through (avg watch / length), shares, saves, likes, comments, follows;
- the retention curve (% still watching at each second) where Insights shows it, read per reel;
- rates per reach (share+save per 1,000 reach) and log views.
**Things that also move the numbers (controls):** posting hour (IST) and weekday, follower count at posting, posting order and account age, story type (people-led vs animal-only), length, trial reel or not, caption and hashtags, cover frame, Facebook cross-post.

## 6. Features
**TRIBE (per second):** predicted cortical response with and without words (20,484 points on the fsaverage5 surface).
- Global field power (spread of the response across the cortex): mean, first 3 s, last 3 s, slope, dips per minute.
- Mean response per brain region, over the whole reel and over the first 3 s: the 22 HCP-MMP1 "combined" regions (TRIBE's own `get_hcp_vertex_labels`), which include the insula and orbital/medial prefrontal value regions.
**Raw encoder features (cached on the pod):** V-JEPA 2 (video), DINOv2 (frames), Wav2Vec-BERT (audio), Llama 3.2 3B (words), as TRIBE uses them; kept for a later model, not in the frozen analysis.
**Context:** length, days since our first reel, posting hour (IST).
**Baselines:** context plus loudness (EBU R128) and motion (frame difference): mean, first 3 s, slope; cuts per minute; start of speech and words per second; first-frame brightness.
**ViralAnalyser:** its overall score from the no-words predictions (its five formulas reimplemented; checked to give 47 on the eagle reel, as the analyser did).

## 7. Analysis (code: `study/analyze.py`)
- **Outcomes:** primary: watch-through (average watch time ÷ length) and log(1 + shares and saves per 1,000 reached); secondary: average watch time, log views. Reels whose metrics were read under 7 days after posting are left out; metrics are read again just before the real run.
- **Feature sets:** context, baseline, ViralAnalyser score, TRIBE field power, TRIBE regions (with words), TRIBE regions (no words), all TRIBE, baseline + all TRIBE.
- **Model:** standardise, ridge regression with the penalty chosen inside each training fold; leave-one-reel-out predictions; score = prediction R² (1 − error of the predictions ÷ error of guessing the average; 0 = no better than the average).
- **Uncertainty:** 95% bootstrap interval over reels; permutation p (500 shuffles of the outcomes, whole model refitted).
- **Pre-registered comparisons (bootstrap of the R² difference):** H1 all TRIBE vs baseline, and baseline + TRIBE vs baseline; H3 all TRIBE vs ViralAnalyser score; H4 regions with words vs without.
- **Single scores, as Sahu & Pandey reported TRIBE:** ViralAnalyser overall, field-power mean, field-power first 3 s, each correlated with each outcome: r, 95% interval, Bayes factor for no effect (BF01), and "equivalent to no effect" when the 90% interval lies inside ±0.14.
- **Deviation (5 Dec 2026, after the first real look at 15 reels):** the score was the correlation of leave-one-out predictions with the outcome, with bootstrap intervals, BF01 and the equivalence test on that correlation. A feature set with no signal makes leave-one-out fall back to the other reels' average, which correlates −1 with the left-out reel, so those numbers were wrong (e.g. r = −1.00 for the ViralAnalyser score). Switched to prediction R² and moved BF01 and equivalence to the single scores. Feature sets, outcomes, model and permutation tests unchanged; the earlier permutation p values were valid.
- **Deviation (5 Dec 2026, owner's decision, made while the final run was still running and before any held-out result was seen):** the 3 newest reels (posted 29–30 Nov, 5.6–6.6 days old at the final read) are scored too, because nearly all engagement arrives in the first days. The locked run (7-day rule: 61 training reels, 16 held out) is reported as planned. Beside it, a second run keeps the same 61 training reels and holds out all 19 newer reels (`study/final_with_newest.py`, which sets the age limit to 5 days and the held-out share to 19 of 80, and leaves `analyze.py` untouched). H5 is tested on both held-out sets.
- **Deviation (5 Dec 2026, H6 run):** the first run of `study/swap_test.py` printed its tables and stopped before the H6 lines because a maths library (mpmath) was missing. It was run again with the library added (`uv run --with mpmath study/swap_test.py`); the script is unchanged (same hash) and the tables are identical. A check made after the result was seen (watch-through on @swapscene.ai with length held fixed) is exploratory: `swap/results/exploratory_watch_through_2026-12-05.txt`.
- **Deviation (5 Dec 2026, owner's decision, before any number of a new @swapscene.ai reel was looked at):** H7's minimum is 14 new reels, not the 20 first written (20 detect 0.5 about 7 times in 10, 0.6 about 9 in 10). Only that number changed in `study/swap_h7.py` (hash 2653becab54e7815 → ad297fc0128ffc15).
- **Within reel (H2):** needs per-second retention curves, which Instagram's API does not give; done only if curves can be read from Insights by hand.
- **Freeze before looking:** the code runs on shuffled outcomes (whole metric rows moved between reels) until `--freeze` stores its hash; `--real` refuses to run if the code changed after that. The newest 20% of reels are held out and scored once, last (`--final`).
- **Check:** `analyze.py selftest` plants a brain-region effect in 80 synthetic reels; the method finds it (p 0.01), finds nothing in an outcome with no effect, in the baseline, or after shuffling, scores a no-information model at R² ≈ 0 (not r = −1), and its ViralAnalyser scores match the analyser's own on the eagle reel.
- **Power:** 80 reels (about 64 for training) detect about r ≥ 0.31–0.35 (80% power, α = 0.05); ~200 reels about r ≥ 0.2; ~350 about r ≥ 0.15. Phase 1 is a pilot; the strong claims come from phase 2.

## 8. Compute so far
- TRIBE v2 (our patched copy: Meta's code plus the long-clip word fix, issue #85) on a Community RTX 5000 Ada at $0.49/h; about 10 min per film, mostly the video model; 31 films ≈ 5–6 h ≈ $3.
- Text model: `unsloth/Llama-3.2-3B`, a public copy of Meta's Llama 3.2 3B (its two weight files are the same files as in `meta-llama/Llama-3.2-3B`: both repositories list the same git-lfs pointers, so the same SHA-256 and size; the tokenizer and configuration files were re-saved and differ). No rerun with the official files (owner, 5 Dec 2026: it is the same model); the paper names the copy that was used.
- tribeV2_ViralAnalyser eagle test done ($0.32 including failed hosts).

## 9. Risks
- Small n, especially in phase 1.
- Instagram's distribution is noisy (the second push is partly luck); controls and rates help but won't remove it.
- Retention curves may need reading by hand from Insights.
- Licence: TRIBE v2 is CC BY-NC; this is non-commercial research.

## 10. Steps
1. Finish the 31-film TRIBE batch (running) and fetch predictions, word timings and features.
2. Read the 31 reels' metrics from Meta Business Suite; save raw.
3. Compute baselines and ViralAnalyser scores locally.
4. Write and freeze the analysis on shuffled outcomes; then run phase 1.
5. Download the remaining posted reels; TRIBE on them in one rental; phase 2.
6. Write up: arXiv preprint with code, reel manifest and the metric-reading method.
