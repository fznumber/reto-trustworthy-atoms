# Solution completeness review — Challenge 1.18 "Can we trust the atoms?"

**Branch:** `analisis-extra` · **Date:** 2026-12-17 · Based primarily on the two
archived notebooks and the `reunion/` package they call.

This is an end-to-end audit of whether Team Tilcayos has a *complete* solution
for the challenge. The verdict is checked against (a) the challenge's own
["What to submit"](../../../michack3-trustworthy-atoms/README.md) list, (b) the
[evaluation protocol](../../../michack3-trustworthy-atoms/docs/evaluation.md),
and (c) the official hackathon submission page.

## TL;DR

**The code solution is complete and was verified to run end-to-end with the
official scorer.** On 288 held-out validation images our method reaches
**F1 0.9850** (mean error 0.31 px), beating the Gaussian baseline by
**+0.029 F1 (95% CI 0.019–0.042, significant)** and the raw baseline by +0.128.
The official-contract prediction CSV, the selective reliability curve and the
required 4-panel figure are all produced automatically.

**What is still missing is not code, it is packaging of two submission
artifacts** (the ~2-min video and the 1–2 page English summary) and one
scientific run (the method evaluated on the *official experimental* images with
the official scorer, rather than only on the team's own bench).

## What the solution actually is

Three independent lines, all present in the repo:

1. **`reunion/method/` — the final method** (`predict(image)`): raw image →
   Restormer denoiser (3.0 M params, weights in `reunion/weights/m_restormer.pt`)
   → **unmodified official atom finder** → evidence check on the *raw* image →
   per-atom + per-image confidence, each atom flagged green/red. This is the
   piece that satisfies the challenge.
2. **`src/trustatoms/` — notebook 01 experiments**: two denoisers (ResUNet,
   NAFNet) on the noise ladder plus a detection audit (Patterson + one-class
   SVM + Delaunay).
3. **`src/confstem/` — conformal confidence**: risk-control calibration of the
   image confidence with a statistical guarantee.

The headline "cruce" method and the leaderboard live in line 1; lines 2–3 are
supporting experiments.

## Verification performed (not just inspection)

I converted the team's held-out validation set (`reunion/datos/validacion.npz`,
24 scenes × 12 noise levels = 288 images) into the official prepared format and
ran `reunion/method/report.py` end-to-end. This exercises the **official
`atoms_challenge` scorer**, not the team's own bench. Outputs are committed in
[`resultados/official_eval_validation/`](../../resultados/official_eval_validation/).

### Full-coverage scores (official scorer, 288 images, 24 scenes)

| Method | Precision | Recall | F1 | F1 95% CI | Error px | Invented | Missed | Imgs F1<0.8 |
|---|---|---|---|---|---|---|---|---|
| raw | 0.7960 | 0.9279 | 0.8569 | 0.819–0.888 | 0.730 | 4672 | 1416 | 68 |
| gaussian | 0.9914 | 0.9227 | 0.9558 | 0.932–0.975 | 0.452 | 158 | 1519 | 6 |
| **ours** | **0.9938** | **0.9763** | **0.9850** | **0.970–0.996** | **0.310** | **119** | **465** | **3** |

Gain vs gaussian: **+0.029 F1 (CI 0.019–0.042)** — the interval excludes 0, so
the improvement is real and not a draw-of-the-dice. Crucially our method
improves **both** detection (fewer missed: 465 vs 1519) **and** matched-only
error (0.31 vs 0.45 px), so it is not the classic "better error by dropping hard
atoms" artifact the challenge warns about.

### The confidence mechanism works (official scorer flags)

| checkable | flag | atoms | fraction correct |
|---|---|---|---|
| True | green | 18856 | **0.9997** |
| True | red | 325 | 0.902 |
| False | red | 117 | 0.308 |

Green atoms are almost always real (99.97%); red atoms concentrate the
unreliable ones; and the 2 images where the raw noise is not measurable are
flagged red *by default* (and indeed only 31% of those would have been correct).
This is exactly the behavior the challenge asks for.

### Reliability vs coverage (selective curve, ours)

| Coverage | Accepted | Failure rate | Reliable yield | F1 accepted |
|---|---|---|---|---|
| 0.25 | 72 | 0.000 | 0.25 | 0.9981 |
| 0.50 | 144 | 0.000 | 0.50 | 0.9979 |
| 0.75 | 216 | 0.000 | 0.75 | 0.9980 |
| 1.00 | 288 | 0.010 | **0.990** | 0.9850 |

### The required figure

`resultados/official_eval_validation/figure.png` has the four panels the
challenge mandates: original · enhanced (Restormer) · reference vs prediction
(correct / invented / missed) · unreliable regions (green/red). The worst image
in the batch is shown as the discussed failure.

## Checklist against the challenge "What to submit"

| # | Requirement | Status | Evidence |
|---|---|---|---|
| 1 | Runnable method + environment, external data/models declared | ✅ | `reunion/method`, `requirements.txt`, README attribution block |
| 2 | Coordinates + image confidence in the prediction CSV contract | ✅ verified | `predictions_ours.csv` header `image_id,x,y,confidence,image_confidence` |
| 3 | Full-coverage detection/localization + reliability vs coverage | ✅ verified | `table_scores.csv`, `table_coverage.csv`, bootstrap CIs over scenes |
| 4 | One figure (original/enhanced/refs/predictions/unreliable) + a failure | ✅ verified | `official_eval_validation/figure.png` |
| 5 | Short scientific interpretation (what it does / does not establish) | ⚠️ partial | Spanish reports + nb2 narrative exist; **English 1–2 page summary pending** |

## Checklist against the hackathon submission page

| Deliverable | Status |
|---|---|
| Public code link + README | ✅ repo + English README, commit pinned in `submissions/` |
| ~2 min video | ⏳ pending (to be recorded) |
| 1–2 page summary (English) | ⏳ pending |
| All solutions in one submission | ✅ three lines in one repo |

## Gaps and risks (ranked)

1. **No official-scorer run on the *experimental* (real Pt/CeO₂, BiFeO₃) images
   is committed.** The validation above is synthetic (team's own held-out
   scenes). Real-image transfer currently rests on the team bench numbers in
   `reunion/resultados/leaderboard.csv` (columns `bfo`, `particle_1`,
   `in_situ`, `grain`), produced by `banco.py`, **not** by the official scorer.
   *Recommended before/with submission:* run `python -m method --data
   data/prepared/experimental --split test --out outputs/experimental` and
   commit the result. This is the single most valuable missing number.
2. **Leaderboard numbers come from a different evaluator than the one above.**
   `banco.py` uses the official finder + `localization_metrics`, but with the
   team's own synthetic noise recipe and hole-insertion — not the official
   prepared datasets. Both are legitimate, but a reader must not read
   `leaderboard.csv` F1 as an official-scorer F1. (The README limitations
   already say the "Reto" column is validation-style; this review confirms it.)
3. **The video and the English summary are the only hard blockers** for the
   hackathon form; the code requirement is already satisfiable with a pinned
   commit.
4. **Minor, already handled:** `einops` was missing from the unified
   `requirements.txt` for the Restormer path — now present; the archived
   notebook 01 keeps a known duplicated-ResUNet number (documented, not a
   solution gap).

## Bottom line

As a *code* submission the solution is **complete, runs, and is competitive**:
it beats both baselines on detection and error with a significant margin, ships
a working calibrated confidence, and emits every artifact the scorer expects.
To make the submission itself complete, the team needs the **video**, the
**1–2 page English summary**, and ideally one **official-scorer experimental
run** to back the real-image transfer claim with the same evaluator used above.
