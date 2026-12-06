# Simulated brain responses and short-video performance: a pre-registered pilot of TRIBE v2 on Instagram Reels from two channels

**Saad Anwer**, independent researcher

**Version 1, December 2026.** The pre-registered confirmation test described in Section 5.4 (H7) had not been run when this version was written.

## Abstract

Brain activity measured in small groups of viewers can forecast how videos perform in the market. Meta's TRIBE v2 predicts an average viewer's fMRI response from a video's picture, sound and words, which raises a practical question: can simulated brain responses replace the scanner for forecasting short-form video performance? We ran TRIBE v2 on 80 Instagram Reels from one narrated folk-tale channel and 18 Reels from a second channel, and related summary features of the predicted cortical response to platform metrics read through the Instagram API. The analysis code was frozen on shuffled outcomes before the real metrics were used, the newest 20% of reels were held out and scored once, and every later hypothesis was written down before its data were read. Most pre-registered tests found no effect. No feature set predicted shares and saves or views. The overall score of an open review tool built on TRIBE had no predictive value. A gain in predicting watch-through (average watch time divided by length) in the training reels did not carry over to held-out reels, and a hypothesis about the opening sound, found by searching the training reels, failed on held-out reels. Seconds watched could be predicted on held-out reels, but reel length explains most of that, and the prediction did not transfer to the second channel. One exploratory result stands out: a ridge model on TRIBE's region-wise responses, trained only on the first channel, predicted watch-through on 14 reels of the second channel (r = 0.78; 0.62 with reel length held fixed). This was not a planned test and rests on 14 reels. A confirmation test on new reels is pre-registered.

## 1. Introduction

Neuroforecasting studies show that brain activity in a few dozen scanned viewers can forecast aggregate behaviour in people who were never scanned, including how often and how long internet videos are watched [1, 2, 3]. Scanning is expensive, so this approach has stayed in the laboratory.

Encoding models change the cost. TRIBE v2 [4] predicts whole-cortex fMRI responses to naturalistic video from features of the picture, the sound and the words. If its predictions carry the same forecasting signal as real scans, any creator could estimate a video's performance before posting it. Open tools already build on it: tribeV2_ViralAnalyser [5] reviews short videos with TRIBE v2 and reports five heuristic scores and an overall score, while stating that it is not a guaranteed predictor of virality.

The evidence so far is thin. The one direct test we know of, by Sahu and Pandey [6], compared a global signal from the original TRIBE model [15] with YouTube "most replayed" curves for 48 videos. It found no effect once position in the video was controlled (partial r = 0.058, 95% interval -0.04 to 0.15) and no gain over loudness and motion. A related audit by Rodrigues [16] used TRIBE v2's predicted responses to forecast the memorability of short videos and compared them with the model's own visual backbone as a matched control; which of the two did better depended on the dataset.

TRIBE v2 is presented as predicting brain responses to almost any sight or sound, so running reels through it is its intended use. What its authors do not claim is the next step, from a predicted brain response to how a video performs. That step is what this paper tests, on short-form video with real platform outcomes. It differs from the earlier test in four ways:

1. The outcomes are per-reel platform metrics for Instagram Reels (watch time, shares, saves, views), not within-video replay curves.
2. The main sample comes from one channel with one style, which removes differences of genre, format and audience between videos.
3. TRIBE is run with and without the word events, to see what narration adds.
4. A small supervised model is trained on the channel's own outcomes and compared with TRIBE's raw signal, with the heuristic score, and with simple measures such as loudness and motion. It is then applied to a second channel.

The study is a pilot. Its value lies less in its size than in its discipline: the analysis was frozen before the outcomes were used, a held-out set was scored once, and failed hypotheses are reported next to the one result that looks promising.

## 2. Data

### 2.1 Channels

**Channel A (Five Wise Tales)** posts narrated animated folk tales, one story per reel, with the same narration voice throughout. All 80 reels posted between 22 October and 30 November 2026 were used, as posted.

**Channel B (@swapscene.ai)** posts AI-generated film episodes and short clips. It had 18 reels on 5 December 2026. The 14 reels posted between 11 and 26 November were old enough to be used.

Both channels belong to the same owner. The two channels differ strongly in format (Table 1): Channel A reels are 61 to 154 s long and narrated throughout; nine of the 14 Channel B reels are under 26 s, and they carry about half as many words per second.

### 2.2 Outcomes

Metrics were read through the Instagram Graph API and saved raw before any analysis. Four outcomes were fixed in advance:

- **Watch-through** (primary): average watch time divided by reel length.
- **Shares and saves** (primary): log(1 + shares and saves per 1,000 accounts reached).
- **Seconds watched** (secondary): average watch time in seconds.
- **Views** (secondary): log views.

The plan required metrics to be read at least 7 days after posting. Section 3.5 lists the deviations from the plan, including a second run that lowers this limit to 5 days.

**Table 1. The reels.** Median [range] unless stated.

| Set | n | Posted | Length (s) | Views | Seconds watched | Watch-through, mean (SD) [range] | r(length, watch-through) | r(length, seconds watched) |
|---|---|---|---|---|---|---|---|---|
| A, training | 61 | 22 Oct to 20 Nov | 99.7 [60.8 to 153.6] | 1,544 [335 to 4,480] | 26.9 [15.7 to 59.7] | 0.284 (0.081) [0.16 to 0.57] | 0.03 | 0.64 |
| A, held out (7-day rule) | 16 | 21 to 28 Nov | 144.9 [78.9 to 146.3] | 1,303 [590 to 4,927] | 38.0 [18.7 to 52.8] | 0.284 (0.060) [0.16 to 0.37] | 0.06 | 0.64 |
| A, held out (5-day rule) | 19 | 21 to 30 Nov | 145.1 [78.9 to 146.3] | 1,318 [590 to 4,927] | 35.8 [18.7 to 52.8] | 0.280 (0.058) [0.16 to 0.37] | -0.01 | 0.61 |
| B | 14 | 11 to 26 Nov | 21.0 [9.0 to 106.3] | 569 [240 to 31,098] | 8.8 [4.3 to 29.2] | 0.393 (0.173) [0.12 to 0.74] | -0.66 | 0.67 |

Two features of Table 1 matter later. In Channel A, watch-through is unrelated to length and varies little, while seconds watched follows length closely (Figure 1). In Channel B, watch-through varies more than twice as much and falls with length.

![Figure 1](figures/fig_length.png)

**Figure 1. Channel A: reel length against the two watch-time outcomes, all 80 reels.** Seconds watched rises with length (r = 0.66); watch-through does not (r = 0.01). Most held-out reels are about 145 s long.

## 3. Methods

### 3.1 Predicted brain responses

Each reel was passed through TRIBE v2 [4] (weights `facebook/tribev2`), which predicts the fMRI response of an average viewer at 20,484 points of the fsaverage5 cortical surface, once per second of video. Its predictions are shifted back by 5 s to compensate for the haemodynamic lag. TRIBE takes its inputs from pretrained encoders of video (V-JEPA 2 [8]), audio (w2v-BERT 2.0 [9]) and words (Llama 3.2 3B [10]), and builds timed word events from the audio track with its own transcription step.

We used Meta's released code with one change: a fix to word timing in clips that TRIBE splits into chunks (upstream issue 85). For the word encoder we used `unsloth/Llama-3.2-3B`, a public copy of Meta's Llama 3.2 3B; its two weight files are the same files as the official ones (the same git-lfs pointers, hence the same SHA-256 and size); only the tokenizer and configuration files were re-saved.

Each reel was predicted twice: with all events, and with the word events removed. Figure 2 shows an example of each kind of output.

![Figure 2](figures/fig_brain_example.png)

**Figure 2. What TRIBE v2 predicts.** Left: the predicted cortical response to one Channel A reel at one second (the second with the largest spread across the cortex). Right: the mean difference between predictions with and without the word events over all 80 Channel A reels; it is largest along the superior temporal cortex (auditory association areas). Lateral views of both hemispheres on the inflated fsaverage5 surface. For illustration only: these maps are not used in any test.

### 3.2 Features

All features are summaries of one reel.

- **TRIBE field power (5 features).** The standard deviation of the predicted response across the cortex at each second, summarised as its mean, its mean over the first 3 s and the last 3 s, its slope, and its number of dips per minute.
- **TRIBE regions (44 features).** The mean predicted response in each of the 22 combined regions of the HCP multimodal parcellation [7], over the whole reel and over the first 3 s. Computed with words and, as a separate set, without words.
- **Heuristic score (1 feature).** The overall score of tribeV2_ViralAnalyser [5], reimplemented from its formulas (commit d5654b9) and computed on the predictions without words, as that tool does by default. Our implementation reproduces the tool's own score on a test reel.
- **Context (4 features).** Reel length, days since the channel's first reel, and posting hour (sine and cosine).
- **Baseline (14 features).** Context plus simple measures of the file itself: loudness (EBU R 128 [11]) and motion (frame difference), each as mean, first 3 s and slope; cuts per minute; brightness of the first frame; the time speech starts; words per second.

Eight feature sets were compared: context, baseline, heuristic score, field power, regions with words, regions without words, all TRIBE (field power and regions with words), and baseline plus all TRIBE.

### 3.3 Model and scoring

Each feature set was scored with the same model: standardisation followed by ridge regression [12], with the penalty chosen inside each training fold from 30 values between 0.01 and 100,000.

In the training reels, predictions were made by leaving one reel out at a time. The score is prediction R²: one minus the squared error of the predictions divided by the squared error of always guessing the average. A value of 0 means no better than the average, and negative values mean worse. Uncertainty is a 95% bootstrap interval over reels (2,000 resamples) and a permutation p-value (500 shuffles of the outcome with the whole model refitted, so the smallest possible p is 0.002).

For the held-out reels of Channel A, models were fitted once on the 61 training reels and applied unchanged. For Channel B, where the test reels come from another channel, models were fitted on all 80 Channel A reels. R² is then measured against the average of the reels the model was fitted on, and the correlation between predictions and outcomes is reported beside it.

Single scores (the heuristic score, mean field power, field power in the first 3 s) were also correlated directly with each outcome, as in [6], with a Bayes factor for no effect and an equivalence test against |r| = 0.14 [13].

### 3.4 Hypotheses and freezing

The hypotheses and the analysis were written down before the outcomes were used.

- **H1.** TRIBE features predict watch-through and shares and saves beyond the baseline (all TRIBE against baseline; baseline plus TRIBE against baseline).
- **H2.** Within a reel, dips in the predicted response line up with drops in retention. Not tested: the API does not give per-second retention curves.
- **H3.** The supervised TRIBE model beats the heuristic score.
- **H4.** Predictions with words beat predictions without words.
- **H5** (added from the training reels, before the final metrics read). The predicted response of early auditory cortex in the first 3 s goes with higher watch-through, with length held fixed.
- **H6** (added after the Channel A results, before any Channel B outcome was analysed). Models trained on all 80 Channel A reels carry over to Channel B: (a) the regions model's predicted seconds watched correlates with real seconds watched; (b) the same holds with reel length held fixed. Both one-sided, α = 0.05.
- **H7** (added after H6, before any outcome of a new reel was looked at). See Section 5.4.

The analysis script ran only on shuffled outcomes until its hash was stored; after that it refused to run on real outcomes if its code had changed. A self-test on synthetic reels checked that the method finds a planted regional effect and nothing else. The newest 20% of reels were held out and scored once, last. Each later test (H5, H6, H7) has its own script whose hash was recorded in the plan before the data were read.

### 3.5 Deviations from the plan

1. **Score.** The first version scored models by the correlation of leave-one-out predictions with the outcome. After a first look at 15 reels this proved wrong: a feature set with no signal falls back to the average of the other reels, which is perfectly anti-correlated with the left-out reel. The score was changed to prediction R². Feature sets, outcomes, model and permutation tests were unchanged.
2. **Three newer reels.** The locked run uses the 7-day rule (61 training reels, 16 held out). Before any held-out result was seen, it was decided to also score the 3 newest reels (5.6 to 6.6 days old at the read). A second run keeps the same 61 training reels and holds out 19. Both are reported.
3. **H6 run.** The first run of the H6 script printed its tables and stopped before the test lines because a library was missing. It was run again unchanged with the library added; the tables were identical.
4. **H7 sample size.** The minimum for H7 was set to 20 new reels and then lowered to 14, before any new reel's outcome was looked at.

## 4. Results in Channel A

### 4.1 Training reels

**Table 2. Leave-one-out prediction R² in the 61 training reels**, with 95% bootstrap interval and permutation p.

| Feature set | Features | Watch-through | p | Seconds watched | p |
|---|---|---|---|---|---|
| Context | 4 | 0.072 [-0.113, 0.166] | 0.010 | 0.422 [0.221, 0.559] | 0.002 |
| Baseline | 14 | 0.047 [-0.174, 0.161] | 0.020 | 0.366 [0.139, 0.525] | 0.002 |
| Heuristic score | 1 | -0.042 [-0.173, 0.010] | 0.617 | -0.034 [-0.127, -0.034] | 0.250 |
| TRIBE field power | 5 | -0.014 [-0.175, 0.067] | 0.066 | 0.216 [-0.020, 0.360] | 0.002 |
| TRIBE regions, with words | 44 | 0.041 [-0.372, 0.244] | 0.012 | 0.316 [-0.004, 0.532] | 0.002 |
| TRIBE regions, no words | 44 | 0.035 [-0.122, 0.144] | 0.038 | 0.390 [0.170, 0.554] | 0.002 |
| All TRIBE | 49 | -0.027 [-0.500, 0.231] | 0.094 | 0.479 [0.196, 0.671] | 0.002 |
| Baseline + all TRIBE | 63 | 0.210 [-0.013, 0.335] | 0.002 | 0.433 [0.215, 0.596] | 0.002 |

For shares and saves and for views, every feature set scored at or below zero (R² between -0.144 and -0.036 for shares and saves, and between -0.134 and -0.034 for views; all permutation p ≥ 0.37).

The pre-registered comparisons gave the following.

- **H1.** For watch-through, adding TRIBE to the baseline raised R² by 0.163 (95% interval 0.055 to 0.278). All TRIBE alone did not beat the baseline (difference -0.073, interval -0.506 to 0.203). For seconds watched neither comparison excluded zero (0.113, interval -0.122 to 0.319; and 0.067, interval -0.053 to 0.198). For shares and saves and for views there was no gain.
- **H3.** The supervised TRIBE model beat the heuristic score for seconds watched (difference 0.513, interval 0.254 to 0.724) and for no other outcome; for views it was slightly worse (-0.063, interval -0.170 to -0.021).
- **H4.** Words did not help. Regions with words against regions without words: 0.006 for watch-through (interval -0.358 to 0.196), -0.074 for seconds watched (interval -0.296 to 0.070).

**Single scores.** The heuristic score correlated r = 0.21 with watch-through (95% interval -0.04 to 0.44, p = 0.10) and between -0.14 and 0.11 with the other outcomes. Mean field power correlated negatively with seconds watched (r = -0.46, interval -0.63 to -0.23), as did field power in the first 3 s (r = -0.34, interval -0.55 to -0.10); we did not test whether this reflects reel length. All other correlations had |r| ≤ 0.22 and p ≥ 0.09. No score could be declared equivalent to zero at |r| = 0.14, because 61 reels give intervals that are too wide.

### 4.2 Held-out reels

**Table 3. Held-out reels of Channel A.** Models fitted on the 61 training reels. Each cell gives R² against the training average, with the correlation in brackets.

| Feature set | Watch-through, 16 | Watch-through, 19 | Seconds watched, 16 | Seconds watched, 19 |
|---|---|---|---|---|
| Context | -0.449 (0.15) | -0.570 (0.18) | 0.318 (0.63) | 0.178 (0.60) |
| Baseline | -0.474 (0.05) | -0.651 (0.13) | 0.196 (0.39) | 0.091 (0.37) |
| Heuristic score | -0.012 (0.06) | -0.016 (0.04) | 0.000 (0.38) | 0.000 (0.28) |
| TRIBE field power | -0.226 (-0.45) | -0.235 (-0.45) | 0.174 (0.25) | 0.121 (0.24) |
| TRIBE regions, with words | 0.075 (0.31) | 0.119 (0.38) | 0.401 (0.45) | 0.387 (0.44) |
| TRIBE regions, no words | 0.101 (0.50) | 0.067 (0.50) | 0.452 (0.54) | 0.346 (0.47) |
| All TRIBE | -0.042 (0.11) | -0.008 (0.17) | -0.384 (0.38) | -0.449 (0.35) |
| Baseline + all TRIBE | -0.129 (0.15) | -0.084 (0.26) | 0.374 (0.41) | 0.367 (0.43) |

**Watch-through.** The training gain did not carry over (Figure 3). The combined set that scored 0.210 in training scored -0.129 and -0.084 on held-out reels, and the baseline alone scored far below zero. The region sets stayed slightly positive (R² 0.07 to 0.12).

![Figure 3](figures/fig_training_vs_heldout.png)

**Figure 3. Prediction R² in the training reels and on the 16 held-out reels of Channel A, by feature set.** Training values are leave-one-out; held-out values come from models fitted once on the training reels. For watch-through, the gain from adding TRIBE to the baseline (0.21) falls below zero on held-out reels.

An exploratory look explains the negative values. In training, reels whose narration starts within the first second had higher watch-through (0.320, n = 25) than the rest (0.259, n = 36), and the simple measures learned this. Every held-out reel starts with narration, yet their watch-through averaged 0.28, the same as the training average. The models therefore predicted a level that did not arrive.

**Seconds watched.** The region sets predicted seconds watched on held-out reels with R² of 0.35 to 0.45. This should be read with care. Reel length alone correlates 0.61 to 0.64 with seconds watched in every Channel A set (Table 1), the held-out reels are longer than the training reels (median 145 s against 100 s), and the context set, which contains length, reached a higher correlation (0.60 to 0.63) than the region sets (0.44 to 0.54). No pre-registered comparison for seconds watched excluded zero. We conclude that seconds watched is predictable within the channel mainly because of length, and that the data do not show a TRIBE contribution beyond it.

**Shares and saves, and views.** R² stayed between -0.12 and 0.01 for every feature set on both held-out sets. For shares and saves the three sets that include regions with words showed positive correlations (0.43 to 0.48) with R² near zero, because the fitted models barely moved from the average. With 16 to 19 reels and many feature sets we do not interpret this, and the same feature sets gave negative correlations in Channel B (Table 4).

### 4.3 The opening sound (H5)

In the training reels, the predicted response of early auditory cortex in the first 3 s went with higher watch-through when length was held fixed (partial r = 0.58). This came from a search over 108 features (false discovery rate q < 0.001 [14]) and was registered as H5 before the held-out reels were scored.

It was not supported: partial r = 0.17 on the 16 held-out reels (one-sided p = 0.27) and 0.27 on the 19 (p = 0.14). The likely reading is the one given above. The feature mostly marked whether narration starts at once, and that split did not persist. The held-out set was also too small to detect a moderate effect reliably.

## 5. Results in Channel B

### 5.1 The planned test (H6)

Models were fitted on all 80 Channel A reels and applied to the 14 Channel B reels.

- **H6a, carry-over of seconds watched:** r = -0.16, one-sided p = 0.71. Not supported.
- **H6b, the same with length held fixed:** partial r = 0.34, one-sided p = 0.13. Not supported.

The failure has a simple cause. The regions model had learned seconds watched from reels of 61 to 154 s and predicted 12 to 67 s watched for Channel B reels, most of which are under 26 s long. A model of seconds watched that does not know the reel's length cannot transfer between formats.

**Table 4. Channel B, 14 reels.** Models fitted on all 80 Channel A reels. Correlation between predictions and outcomes, with R² against the Channel A average in brackets.

| Feature set | Watch-through | Shares and saves | Seconds watched | Views |
|---|---|---|---|---|
| Context | -0.70 (-0.233) | -0.21 (0.000) | 0.59 (0.846) | 0.12 (0.000) |
| Baseline | -0.56 (-0.167) | 0.37 (0.000) | 0.42 (0.689) | -0.02 (0.000) |
| Heuristic score | 0.12 (0.000) | -0.17 (0.000) | -0.10 (0.000) | -0.16 (0.000) |
| TRIBE field power | -0.21 (-0.043) | -0.50 (0.000) | -0.07 (0.494) | 0.01 (0.000) |
| TRIBE regions, with words | 0.78 (0.720) | -0.27 (-0.070) | -0.16 (-1.768) | 0.49 (0.029) |
| TRIBE regions, no words | 0.44 (0.313) | -0.36 (-0.019) | -0.71 (-0.715) | 0.34 (0.000) |
| All TRIBE | 0.73 (0.450) | -0.29 (-0.076) | -0.28 (-0.794) | 0.45 (0.019) |
| Baseline + all TRIBE | 0.61 (0.313) | -0.24 (-0.054) | -0.33 (-0.484) | 0.42 (0.001) |

R² for seconds watched in Table 4 is measured against the Channel A average, which is far from Channel B's level, so any model that knows length scores well there; the correlations are the fairer guide.

### 5.2 An exploratory result: watch-through carried over

One cell of Table 4 stands out. The regions model with words, fitted to Channel A watch-through, predicted Channel B watch-through with r = 0.78 and R² = 0.72. The model fitted on only the 61 training reels gave r = 0.73 and R² = 0.53.

This was not the planned test, so we treat it as exploratory and checked it in three ways after seeing it.

- **Length.** In Channel B, short reels are watched proportionally more (r = -0.66 between length and watch-through), and the model's predictions also fall with length (r = -0.65). With length held fixed the correlation is 0.62 (p = 0.025); with log length held fixed it is also 0.62.
- **Words.** The same model without words gives r = 0.44, and 0.10 with length held fixed.
- **Multiple comparisons.** Table 4 has 32 cells. The uncorrected two-sided p for r = 0.78 with 14 reels is 0.001, which is 0.033 after a Bonferroni correction for 32. The length-adjusted value does not survive that correction.

Figure 4 and Table 5 give the 14 reels.

![Figure 4](figures/fig_channel_b.png)

**Figure 4. Channel B: real watch-through against the prediction of the model trained on Channel A, 14 reels.** Left: regions with words. Right: regions without words. The line marks a perfect prediction. Exploratory.

**Table 5. Channel B reels: real watch-through and the Channel A model's prediction.** Ordered by posting time.

| Reel | Length (s) | Real | Predicted, with words | Predicted, no words |
|---|---|---|---|---|
| 1 | 14.1 | 0.52 | 0.42 | 0.35 |
| 2 | 13.9 | 0.43 | 0.47 | 0.29 |
| 3 | 25.1 | 0.40 | 0.40 | 0.31 |
| 4 | 19.5 | 0.36 | 0.56 | 0.39 |
| 5 | 9.0 | 0.74 | 0.54 | 0.35 |
| 6 | 22.0 | 0.54 | 0.43 | 0.36 |
| 7 | 19.9 | 0.55 | 0.46 | 0.36 |
| 8 | 106.4 | 0.15 | 0.23 | 0.33 |
| 9 | 17.0 | 0.37 | 0.37 | 0.41 |
| 10 | 13.7 | 0.32 | 0.24 | 0.34 |
| 11 | 48.1 | 0.51 | 0.55 | 0.32 |
| 12 | 57.3 | 0.17 | 0.21 | 0.27 |
| 13 | 63.4 | 0.12 | 0.21 | 0.28 |
| 14 | 88.0 | 0.33 | 0.18 | 0.26 |

### 5.3 Views

Views were not predictable in either channel. The fitted models predicted close to the Channel A average for every reel, including the most viewed reel of each channel (4,927 views in Channel A and 31,098 in Channel B).

### 5.4 A registered confirmation test (H7)

This test is registered and has not been run. Its result will be reported in a later version of this paper.

H7 tests the result of Section 5.2 on new reels only: Channel B reels posted on or after 1 December 2026 and at least 5 days old when their metrics are read. The model is fixed: regions with words, fitted to watch-through on all 80 Channel A reels with their metrics as read on 5 December 2026. Two one-sided tests at α = 0.05: (a) predicted watch-through correlates with real watch-through; (b) the same holds with reel length held fixed. The script refuses to run with fewer than 14 new reels and refuses a second run. With 14 reels, a true correlation of 0.5 is detected a little over half the time and 0.6 about seven times in ten, so a miss would be weak evidence against the effect.

## 6. Discussion

**What did not work.** Nothing predicted shares and saves or views, in training, on held-out reels, or in the second channel. The heuristic score and field power, which use TRIBE's raw signal without training, had no predictive value for any outcome. This agrees with the null result of Sahu and Pandey [6] on a different platform and outcome. A hypothesis found by searching the training reels (the opening sound) failed on held-out reels, as did the apparent gain in watch-through from adding TRIBE to simple measures. Both are examples of effects that look strong in 61 reels and are not there in the next 16.

**What depends on length.** Seconds watched was the most predictable outcome, but it follows reel length. Within one channel that makes it easy to predict and uninformative; across channels with different formats it does not transfer.

**What may be real.** Watch-through is free of length by construction, and it is the one outcome where a model trained on one channel predicted another. The size of the correlation (0.78) should be discounted, since it was selected from 32 cells and rests on 14 reels. Two things make it worth a confirmation test. The predictions are close in level as well as in order (R² = 0.72 against the other channel's average), which a spurious ranking would not give. And the pattern is specific: it needs the word events, and it weakens but does not vanish when length is held fixed.

Why would the same model do little within Channel A (R² 0.07 to 0.12 on held-out reels) and much more in Channel B? One candidate is range. Channel A reels share one style and their watch-through has a standard deviation of 0.06 to 0.08; Channel B's is 0.17. A weak relation is easier to see when the outcome varies more. This is an interpretation, not a tested claim, and other explanations remain open: Channel B reels are far shorter and carry fewer words than anything the model was trained on, so the model is extrapolating, and regularised linear models can produce orderly predictions outside their training range for reasons unrelated to the outcome.

**Words.** Within Channel A, word events added nothing measurable (H4). In Channel B the exploratory result depended on them. We do not resolve this here.

### Limitations

- **Sample size.** The Channel A tests rest on 61 training reels and 16 to 19 held-out reels; the Channel B tests rest on models trained on all 80 Channel A reels and 14 test reels. At these sizes only large effects can be detected, and equivalence to zero could not be established for any score.
- **No viral reels.** Views ranged from 335 to 4,927 in Channel A, and only one Channel B reel passed 2,000 (31,098). The study therefore tests whether differences among ordinary reels can be predicted. It cannot say whether the rare reel that reaches a very large audience could be predicted; that needs a sample that contains such reels.
- **Two channels, one owner.** The channels share an owner and small audiences (median views 1,452 and 569), which limits how far the results generalise.
- **Platform noise.** Distribution on Instagram depends on factors outside the video. Metrics were read between 5 and 45 days after posting.
- **Held-out reels are the newest reels.** Time and style are confounded in Channel A: newer reels are longer and all open with narration.
- **Simulated, not measured.** TRIBE predicts the response of an average brain. We did not compare its predictions with real scans of these videos, and the region summaries may carry stimulus properties such as speech density that have little to do with the brain. We also did not run the matched control of [16], which compares the predicted responses with the encoder features they are computed from; without it, the result of Section 5.2 cannot be attributed to the brain projection rather than to the underlying video, audio and word features. An independent audit reports that TRIBE v2's predictions lack some fine-grained organisation of sensory cortex, including a tonotopic gradient in auditory cortex [17].
- **Word encoder.** We used a public copy of Llama 3.2 3B rather than Meta's official files.
- **No retention curves.** The within-reel hypothesis (H2) could not be tested.

## 7. Conclusion

In a pre-registered pilot on Instagram Reels, simulated brain responses from TRIBE v2 did not predict shares, saves or views, and training-set gains in watch-through did not survive a held-out test. Heuristic scores built on the raw predictions had no value. One exploratory result, the transfer of a watch-through model to a second channel, is strong enough to deserve the confirmation test that is now registered. Until that test is run, the evidence does not support using simulated brain responses to forecast how a short video will perform. Because neither channel had viral reels, the study is silent on whether exceptional reach can be predicted.

## Data and code

The analysis code, the study plan with its dated deviations and script hashes, the reel lists, a per-reel table of every feature and outcome, and the saved outputs of every run are at https://github.com/drocobeth/tribe-reels-pilot. A script there re-runs the reported numbers from the per-reel tables. One function, our re-implementation of the heuristic tool's formulas, is withheld from the public code because that tool grants no licence; the scores it produced are in the tables. The predicted cortical responses for all 94 reels, with the events TRIBE used and the reel lists, are archived on Zenodo (https://doi.org/10.5281/zenodo.24885720) under CC BY-NC 4.0. TRIBE v2 is licensed CC BY-NC 4.0; this is non-commercial research. The outcome data are aggregate metrics of the author's own accounts and contain no data about individual viewers.

## Acknowledgements

The analysis code and this text were prepared with the assistance of Claude, an AI model made by Anthropic. The author reviewed the code, the results and the text and is responsible for the content.

## References

1. Tong LC, Acikalin MY, Genevsky A, Shiv B, Knutson B. Brain activity forecasts video engagement in an internet attention market. *Proceedings of the National Academy of Sciences*. 2020;117(12):6936-6941. doi:10.1073/pnas.1905178117
2. Knutson B, Genevsky A. Neuroforecasting aggregate choice. *Current Directions in Psychological Science*. 2018;27(2):110-115. doi:10.1177/0963721417737877
3. Genevsky A, Tong LC, Knutson B. Neuroforecasting reveals generalizable components of choice. *PNAS Nexus*. 2025;4(2):pgaf029. doi:10.1093/pnasnexus/pgaf029
4. d'Ascoli S, Rapin J, Benchetrit Y, Brooks T, Begany K, Raugel J, Banville H, King J-R. A foundation model of vision, audition, and language for in-silico neuroscience. arXiv:2605.04326, 2026.
5. tribeV2_ViralAnalyser ("TRIBE Review MVP"). GitHub repository, github.com/amirmushichge/tribeV2_ViralAnalyser, commit d5654b9. Accessed December 2026.
6. Sahu B, Pandey S. A global predicted-fMRI drive signal from TRIBE does not predict YouTube replay heatmaps. arXiv:2607.01400, 2026.
7. Glasser MF, Coalson TS, Robinson EC, et al. A multi-modal parcellation of human cerebral cortex. *Nature*. 2016;536(7615):171-178. doi:10.1038/nature18933
8. Assran M, Bardes A, Fan D, et al. V-JEPA 2: Self-supervised video models enable understanding, prediction and planning. arXiv:2506.09985, 2025.
9. Seamless Communication, Barrault L, Chung Y-A, et al. Seamless: Multilingual expressive and streaming speech translation. arXiv:2312.05187, 2023.
10. Grattafiori A, Dubey A, Jauhri A, et al. The Llama 3 herd of models. arXiv:2407.21783, 2024.
11. European Broadcasting Union. Loudness normalisation and permitted maximum level of audio signals. EBU Recommendation R 128, version 5.0. Geneva; 2023.
12. Pedregosa F, Varoquaux G, Gramfort A, et al. Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*. 2011;12(85):2825-2830.
13. Vallat R. Pingouin: statistics in Python. *Journal of Open Source Software*. 2018;3(31):1026. doi:10.21105/joss.01026
14. Benjamini Y, Hochberg Y. Controlling the false discovery rate: a practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society: Series B*. 1995;57(1):289-300. doi:10.1111/j.2517-6161.1995.tb02031.x
15. d'Ascoli S, Rapin J, Benchetrit Y, Banville H, King J-R. TRIBE: TRImodal Brain Encoder for whole-brain fMRI response prediction. *International Conference on Learning Representations*; 2026. arXiv:2507.22229
16. Rodrigues C. Predicted cortex is not a domain-general prior: a matched-control audit of brain-encoding features for video memorability. arXiv:2607.16292, 2026.
17. Strawa J. An in-silico audit of topographic organization in a multimodal brain-response model. arXiv:2611.18105, 2026.
