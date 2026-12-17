# Submission — challenge 1.18 "Can we trust the atoms?"

Deliverables asked by the official [submissions page](https://kaliningroup.github.io/mic_hackathon_3/submissions/). One submission per team.

**Deadline:** December 17, 2026, 11:59 PM EST.

| # | Official requirement | Where | Status |
|---|---|---|---|
| 1 | Short video (~2 minutes) | Script: [`VIDEO_SCRIPT.md`](../VIDEO_SCRIPT.md) | To record after the final evaluation |
| 2 | 1–2 page project summary | [`SUMMARY.md`](../SUMMARY.md) | Final numbers after the evaluation |
| 3 | Public link to the final code, with a README | This repository at a pinned commit; root [`README.md`](../README.md) | Pin the commit after the final evaluation |

`predictions/` will hold the `predictions_ours.csv` of each final test set (challenge format), written by the single final evaluation (`run_final.py`).

Form fields:
- **Team:** Tilcayos
- **Challenge:** 1.18 — Can we trust the atoms?
- **Code link:** `https://github.com/fznumber/reto-trustworthy-atoms/tree/<PINNED-COMMIT>`
- **Approach (short):** AtomDuo — two small Restormers (one cleans the image, one marks the columns) averaged, trained with noise that imitates the real scan trace and fine-tuned on unlabelled real frames against redrawing erased columns; the unmodified official finder; a per-atom confidence from 20 raw-image checks with green/red flags. No atom is deleted.
