# Simulated brain responses and short-video performance

Code, study plan, per-reel tables and saved outputs for the paper

> **Simulated brain responses and short-video performance: a pre-registered pilot of TRIBE v2 on Instagram Reels from two channels.** Saad Anwer, 2026.

- A plain-language summary for non-specialists: [`SUMMARY.md`](SUMMARY.md)
- The paper: [`paper/paper.pdf`](paper/paper.pdf)
- The predicted cortical responses for all 94 reels: [doi.org/10.5281/zenodo.24885720](https://doi.org/10.5281/zenodo.24885720)

## Re-run the numbers

```bash
uv run reproduce.py
```

This needs only [uv](https://docs.astral.sh/uv/) and the two tables in `data/`. It prints the leave-one-out scores of the training reels, the held-out tables, the opening-sound test (H5), the second-channel tables and tests (H6), and the exploratory watch-through result, and it stops with an error if three headline numbers do not match the paper.

## What is here

| Path | Contents |
|---|---|
| `PLAN.md` | The study plan: hypotheses, analysis, and every dated deviation, with the hashes of the test scripts |
| `analyze.py`, `FROZEN.sha256` | The analysis that was frozen on shuffled outcomes before the real outcomes were used |
| `holdout_hearing.py`, `final_with_newest.py`, `swap_test.py`, `swap_h7.py` | The scripts of the later registered tests (H5, the 19-reel run, H6, H7) |
| `read_metrics.py` | How the outcomes were read from the Instagram Graph API |
| `reproduce.py` | Re-runs the paper's numbers from the public tables |
| `data/channel_a_table.csv`, `data/channel_b_table.csv` | One row per reel: every feature and the four outcomes |
| `data/channel_a_reels.tsv`, `data/channel_b_reels.tsv` | Reel name, Instagram media id, posting time (UTC), public link |
| `results/`, `swap/results/` | The saved output of every run reported in the paper |
| `exploratory/` | Scripts of the exploratory looks the paper mentions (the feature search behind H5, the held-out diagnostic, the checks of Section 5.2) |
| `paper/` | The paper, its figures, and the scripts that make the figures, the descriptive table and the PDF |

In `data/channel_a_table.csv` the reels are ordered by posting time. Rows 1 to 61 are the training reels, rows 62 to 77 the 16 held-out reels of the locked run, and rows 62 to 80 the 19 held-out reels of the second run.

## What is not here

- **The videos.** Each reel is public at the link in the reel lists.
- **The predicted brain responses.** They are 1.5 GB and are on Zenodo (link above).
- **The raw Instagram downloads.** The tables give the four outcomes the analysis uses; raw counts are not published.
- **Reels of the second channel posted from 1 December 2026.** They belong to a registered test (H7) that has not been run.

## The registered scripts

`PLAN.md` records the first 16 characters of each test script's SHA-256 before its data were read. The files here match:

| File | SHA-256 starts |
|---|---|
| `holdout_hearing.py` | `65dca2c79d7921c1` |
| `swap_test.py` | `8cd58c86536cdf57` |
| `swap_h7.py` | `ad297fc0128ffc15` |

The scripts are published as they were run, including the local paths of the machine they ran on, so most of them need the unpublished inputs. `reproduce.py` is the entry point that works from this repository alone.

## Two differences from the files as run

1. **`analyze.py`: one function is withheld.** The frozen file (`FROZEN.sha256`, starts `5b781ecb4db5676c`) contains `va_feats`, an 11-line re-implementation of the scoring formulas of [tribeV2_ViralAnalyser](https://github.com/amirmushichge/tribeV2_ViralAnalyser). That repository grants no licence, so the function body is replaced by a stub here and the public file's hash starts `6136a9eca8cdd3cd`. Nothing else differs. The scores the function gave every reel are the `va_*` columns of the tables, so every result can still be re-run. `analyze.py selftest` needs the withheld function and does not run here.
2. **`PLAN.md`: one organisation name is removed** from the licence note in section 9.

## Licence

- Code: MIT (see `LICENSE`).
- `data/`: CC BY-NC 4.0, because the features are derived from TRIBE v2, which is CC BY-NC 4.0.
- `paper/`: © the author.

## Use of AI

The analysis code and the paper's text were prepared with the assistance of Claude, an AI model made by Anthropic. The author reviewed the code, the results and the text and is responsible for the content.
