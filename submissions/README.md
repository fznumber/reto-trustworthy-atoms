# Submissions — Challenge 1.18 "Can we trust the atoms?"

This folder collects the deliverables required by the official
[Hackathon Submissions](https://kaliningroup.github.io/mic_hackathon_3/submissions/)
page. One submission per team per challenge; all solutions of this challenge go
in a single submission.

**Deadline:** December 17, 2026, 11:59 PM EST.
**Form:** [Project submission form (Tally)](https://tally.so/r/rD64k2) — one form per team per challenge.

## Official requirements vs. status

| # | Official requirement | Where | Status |
|---|---|---|---|
| 1 | Short video (~2 minutes) explaining approach and results | `video/` | ⏳ pending — to be recorded |
| 2 | 1–2 page project summary | `document/` | ⏳ pending — to be written |
| 3 | Publicly accessible link to the final code (specific commit, ZIP or notebook), **including a README** | this repository, root [`README.md`](../README.md) | ✅ ready (pin the commit hash in the form) |

### Direct links (copy-paste for the form)

- **Repository @ pinned commit:**
  `https://github.com/fznumber/reto-trustworthy-atoms/tree/efe4038`
- **Notebook 01 — denoising + audit:**
  `https://github.com/fznumber/reto-trustworthy-atoms/blob/efe4038/notebooks/01_denoising_y_auditoria.ipynb`
  ([Colab](https://colab.research.google.com/github/fznumber/reto-trustworthy-atoms/blob/main/notebooks/01_denoising_y_auditoria.ipynb))
- **Notebook 02 — meeting 2026-12-16 (cruce, leaderboard, holes):**
  `https://github.com/fznumber/reto-trustworthy-atoms/blob/efe4038/notebooks/02_reunion_16-dic-2026.ipynb`
  ([Colab](https://colab.research.google.com/github/fznumber/reto-trustworthy-atoms/blob/main/notebooks/02_reunion_16-dic-2026.ipynb))
- **Final method (code that produces the predictions):**
  `https://github.com/fznumber/reto-trustworthy-atoms/tree/efe4038/reunion/method`
| 4 | All solutions of the challenge in a single submission | this repository | ✅ |

Submission form fields to fill in (suggested wording):

- **Team:** Tilcayos
- **Challenge:** 1.18 — Can we trust the atoms?
- **Code link:** `https://github.com/fznumber/reto-trustworthy-atoms/tree/<PINNED-COMMIT>`
- **Approach (short):** two denoising/localizing networks averaged ("cruce"),
  retrained with deliberately deleted atoms so it stops repainting missing
  columns, plus a per-atom confidence audit (Patterson descriptors + one-class
  SVM + raw-image support) and a conformal risk-control ranking of images.
- **Headline results:** F1 0.992 (challenge synthetic validation), 0.975 under
  realistic noise; filled-holes rate on real Pt photos 84/70/34 % → 5/12/4 %
  after hole-aware retraining (see `reunion/resultados/leaderboard.csv`).

> The organizers archive the code on the hackathon GitHub repository and
> credit the team; no pull request is required.

## Folder contents

| Path | Content | Status |
|---|---|---|
| `video/` | ~2 min video (MP4) + captions | pending |
| `document/` | 1–2 page project summary (PDF/Markdown, English) | pending |
| `predictions/` | Standalone prediction CSVs (scorer-compatible) + overlay figures | pending generation — see README, section "Reproducing" |

## Notes

- Numbers quoted anywhere in this folder must come from the frozen CSV/JSON
  files in `reunion/resultados/` and `resultados/`; prose is a view of those
  files, never the other way round.
- Experimental annotations are *approximate references*; a peak is a projected
  atomic column, not a single atom, and a missing peak does not prove a
  vacancy. Keep those caveats in the summary and the video.
