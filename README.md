# Trustworthy Atoms — Challenge 1.18 "Can we trust the atoms?"

Code and results of **Team Tilcayos** for Challenge 1.18 of the
*Machine Learning for Microscopy 3* hackathon (Forschungszentrum Jülich,
2026), leader of the challenge: Bashir Kazimi.

The challenge: localize atomic columns in STEM images, improve localization
after denoising, assign a **confidence** to every image, and — above all —
detect when a network *repaints* atoms that are not in the data.

## The three lines of work

This repository packages the three solutions the team developed:

| # | Solution | Where it lives | What it does |
|---|---|---|---|
| 1 | **Denoising + per-atom audit** | `src/trustatoms/`, `notebooks/01_denoising_y_auditoria.ipynb` | Two denoisers (ResUNet, NAFNet) on the 30-level noise ladder, plus an audit of each detection: Patterson descriptors + one-class SVM, raw-image support, and Delaunay-based phantom atoms. |
| 2 | **"Cruce" (two-network cross) + hole-aware training** | `reunion/`, `notebooks/02_reunion_16-dic-2026.ipynb` | Two networks averaged: one cleans the photo, one marks the atoms. Retrained with deliberately deleted/shuffled atoms so it stops completing the pattern; final method `method/predict(image)` returns detections **with confidence**. |
| 3 | **Conformal confidence** | `src/confstem/` | Risk-control calibration of the image confidence (Clopper–Pearson + Bonferroni), giving `P(failed image | accepted) ≤ α` with a statistical guarantee instead of a bare empirical AUROC. |

## Headline results

All numbers below are frozen in CSV/JSON files; this prose is a view of
those files (`reunion/resultados/` and `resultados/`), never the other way
round.

**Challenge-style synthetic validation — `reunion/resultados/leaderboard.csv`**
(15 models compared; the full table with all models is in that file):

| Model | F1 (challenge) | F1 (realistic noise) | Mean error (px) | Filled holes (%) |
|---|---|---|---|---|
| Cruce 3D (two-network cross) | 0.9913 | 0.9755 | 0.2745 | 13.1 |
| Cruce básico | 0.9919 | 0.9757 | 0.2751 | 13.7 |

Hole-aware retraining is what moves the headline honesty metric: the
**filled-holes rate on the real Pt photos drops from 84/70/34 % to 5/12/4 %**
after training with deleted atoms (`reunion/resultados/mejoras.csv`).

**Noise ladder, held-out test split — `resultados/nb1_ladder_test_comparison.csv`**
(252 images, same official atom finder for every method):

| Method | F1 | Precision | Recall | Mean error (px) |
|---|---|---|---|---|
| Raw (no denoising) | 0.8429 | 0.7665 | 0.9363 | 0.7285 |
| Gaussian (official baseline) | 0.9692 | 0.9915 | 0.9478 | 0.4541 |
| AtomNAFNet | 0.9752 | 0.9957 | 0.9555 | 0.3207 |

> ⚠️ The `resunet` row in that CSV is a **duplicate of NAFNet**: the original
> notebook evaluated the ResUNet cell with the NAFNet weights. The bug is
> fixed in `src/trustatoms/evaluate.py`; the archived notebook keeps the
> original (buggy) stored output with a note at the top. **There is therefore
> no valid ResUNet number in this repository.**

**Experimental (real) images** — `resultados/nb1_experimental_baseline.json`:
the official Gaussian baseline reaches F1 0.9274 with a mean error of
0.2609 px over the 10 annotated experimental images.

## Repository layout

```
.
├── README.md                 ← this file (English)
├── LICENSE                   ← MIT (team) · LICENSE file also in reunion/
├── pyproject.toml            ← packaging for src/confstem and src/trustatoms
├── requirements.txt          ← unified dependencies
├── src/
│   ├── confstem/             ← line 3: conformal risk control for confidence
│   └── trustatoms/           ← line 1: dataset, models, train, audit, evaluate
├── reunion/                  ← line 2: the exact team package (untouched)
│   ├── banco.py, redes.py, redes_unet.py, receta.py, malla.py, graficos.py
│   ├── method/               ← final method: predict(image) with confidence
│   ├── weights/              ← trained weights (31 MB)
│   ├── datos/, imagenes/, resultados/
├── notebooks/
│   ├── 01_denoising_y_auditoria.ipynb   ← line 1 (archived copy + corrections note)
│   └── 02_reunion_16-dic-2026.ipynb     ← line 2 (meeting notebook of 2026-12-16)
├── resultados/               ← frozen metrics extracted from notebook 01
├── origen/                   ← original source ZIP from the team bucket + SHA256
├── submissions/              ← deliverables required by the hackathon
├── documentos/               ← team research reports (mostly Spanish, archived as-is)
└── tests/                    ← test suite for confstem
```

`reunion/` is the team's own package, shipped byte-for-byte from
`origen/reunion_reto118.zip` (SHA256 `8997edd6…6af0c`): it is the code that
produced the numbers above, so it is deliberately **not refactored**.

## Notebooks — direct links

| Notebook | GitHub | Colab |
|---|---|---|
| 01 · Denoising + audit (experiment log) | [open on GitHub](https://github.com/fznumber/reto-trustworthy-atoms/blob/main/notebooks/01_denoising_y_auditoria.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fznumber/reto-trustworthy-atoms/blob/main/notebooks/01_denoising_y_auditoria.ipynb) |
| 02 · Team meeting 2026-12-16 (cruce + leaderboard) | [open on GitHub](https://github.com/fznumber/reto-trustworthy-atoms/blob/main/notebooks/02_reunion_16-dic-2026.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fznumber/reto-trustworthy-atoms/blob/main/notebooks/02_reunion_16-dic-2026.ipynb) |

Notes on running them:

- **Notebook 01** requires the challenge starter `atoms_challenge` and the
  noise-ladder dataset (see the setup cell). Stored outputs are the original
  Colab run of 2026-12-16, with the corrections documented in the first cell.
- **Notebook 02** loads the team package from the local `reunion/` folder when
  opened inside this repository; opened standalone in Colab it falls back to
  downloading `reunion_reto118.zip` from the team bucket (the presigned link
  **expires around 2026-12-24** — after that, upload the ZIP from `origen/`
  manually, as the setup cell suggests).
- For a reproducible citation, pin the commit instead of `main`
  (current HEAD: `efe4038`).

## Reproducing

```bash
# 1) environment
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

# 2) tests (no data download needed)
pytest tests/ -q

# 3) conformal confidence pipeline (synthetic scenes are generated)
python -m confstem.cli --help

# 4) the "cruce" method, using the packaged weights
python -c "import sys; sys.path.insert(0,'reunion'); \
from method.pipeline import predict; print(predict.__doc__)"

# 5) notebook 01 experiments (requires the challenge starter `atoms_challenge`
#    and the noise-ladder dataset; see notebooks/01... for the exact calls)
```

Heavy assets already shipped here (weights, results) mean **no training is
required** to inspect or demo the results. Re-training the ladder models
requires the ladder dataset (~1 GB) and GPU hours.

## Data, licensing and attribution

- **ParticleLocSeg** synthetic scenes: Eliasson & Erni, 2024,
  [Zenodo 10887716](https://doi.org/10.5281/zenodo.10887716), **CC BY 4.0**;
  converted to NPZ and cropped for this project.
- **Experimental data**: Pt/CeO₂ and BiFeO₃ micrographs, including
  BiFeO₃ from [Zenodo 4555979](https://doi.org/10.5281/zenodo.4555979) and
  the Wei et al. set (94 images). Experimental annotations are
  **approximate references**.
- **Code**: MIT (see `LICENSE`). **Restormer**: MIT, see
  `reunion/method/third_party/RESTORMER_LICENSE.md`.
- Challenge starter (`atoms_challenge`): installed separately, not
  redistributed here.

## Limitations (read before citing any number)

Honest caveats, from the team's own review and a physics review of the
experiment notebooks:

1. **A peak is a projected atomic column, not a single atom.** In the
   incoherent, zone-axis, thin-sample limit the intensity of a column
   scales roughly as `n·Z^1.7`, but channeling, probe aberrations, MTF/DQE,
   drift and Poisson dose all break the simple picture. A missing peak does
   not prove a vacancy; a painted peak does not prove an atom.
2. **The filled-holes metric has one face only.** A detector that paints
   nothing scores 0 % filled holes; it must always be read together with
   recall. Filling a hole that is below the Rose detectability threshold is
   *low confidence*, not a confirmed atom — the packaged metric does not yet
   separate the two.
3. **The "challenge" column of `leaderboard.csv` is a validation-style
   column, not the frozen challenge test split.** The frozen test evaluation
   of 2026-12-15 is recorded separately; do not mix the two in a summary.
4. **Experimental annotations are approximate**, several datasets have no
   physical scale (`pixel_size_nm = NaN`), and BiFeO₃ is no longer a clean
   hold-out (oxides were added to training after it failed once).
5. **The audit module's weights are not calibrated** (a fixed threshold,
   not a probability), its Delaunay phantom window assumes a lattice, and
   the raw image is used as a *detectability floor*, not as ground truth.
   Treat it as a per-image warning (AUC ≈ 0.94 in the team's test), never as
   a per-atom detector.
6. **Denoising helps error and high-noise F1; it never materially raises
   F1 at high signal**, where the finder is already precision-limited by
   the prior.

## References

Scientific literature that supports the method and its evaluation. Each line of
the solution is grounded in prior work; metrics in these papers use their own
datasets, tolerances and protocols and **must not be compared directly** with
our hackathon numbers (the challenge fixes a 2-pixel tolerance and full-coverage
evaluation). The full annotated bibliography is in
[`documentos/referencias/Bibliography_Challenge_1_18_Trustworthy_Atoms_v3_EN.docx`](documentos/referencias/Bibliography_Challenge_1_18_Trustworthy_Atoms_v3_EN.docx);
local PDFs are noted below.

**Challenge dataset and benchmark**

- Eliasson, H. & Erni, R. (2024). *Localization and segmentation of atomic
  columns in supported nanoparticles for fast STEM.* npj Comput. Mater. 10, 168.
  [10.1038/s41524-024-01360-0](https://doi.org/10.1038/s41524-024-01360-0) —
  source of the ParticleLocSeg data. PDF in `documentos/informes/`.
- Wei, J. et al. (2023). *Benchmark tests of atom segmentation deep-learning
  models with a consistent dataset.* Microsc. Microanal. 29(2), 552–562.
  [10.1093/micmic/ozac043](https://doi.org/10.1093/micmic/ozac043) — the Wei
  transfer set.

**Atomic-column localization and quantification**

- Nord, M. et al. (2017). *Atomap: automated analysis via 2D Gaussian fitting.*
  Adv. Struct. Chem. Imaging 3, 9.
  [10.1186/s40679-017-0042-5](https://doi.org/10.1186/s40679-017-0042-5)
- Mukherjee, D. et al. (2020). *mpfit: robust fitting with multiple Gaussian
  peaks.* Adv. Struct. Chem. Imaging 6, 1.
  [10.1186/s40679-020-0068-y](https://doi.org/10.1186/s40679-020-0068-y)
- De Backer, A. et al. (2016/2017). *StatSTEM: model-based quantification of
  atomic-resolution EM images.* Ultramicroscopy 171, 104–116
  ([10.1016/j.ultramic.2016.08.018](https://doi.org/10.1016/j.ultramic.2016.08.018),
  preprint PDF `documentos/referencias/135516.pdf`) and J. Phys. Conf. Ser. 902,
  012013 ([10.1088/1742-6596/902/1/012013](https://doi.org/10.1088/1742-6596/902/1/012013)).
- Zhao, Z. et al. (2025). *STEMax_PF: accurate and fast peak-finding for atom
  quantitative analysis.* Microstructures 5, 20250100.
  [10.20517/microstructures.2025.29](https://doi.org/10.20517/microstructures.2025.29) —
  PDF `documentos/referencias/microstructures5029_down.pdf`.
- Han, J. et al. (2022). *Materials property mapping via ML-based sub-pixel
  processing* (Anscombe+BM3D, K-means, center of mass). npj Comput. Mater. 8,
  196. [10.1038/s41524-022-00880-x](https://doi.org/10.1038/s41524-022-00880-x)
- Dwyer, C. (2021). *Quantitative annular dark-field imaging in the STEM — a
  review.* J. Phys. Mater. 4(4), 042006. — physics behind reading an ADF peak
  as a projected column (intensity vs Z, thickness and dose), underpinning our
  Limitations.
  [10.1088/2515-7639/ac1ab8](https://doi.org/10.1088/2515-7639/ac1ab8)

**Denoising / enhancement (our Restormer line)**

- Mevenkamp, N. et al. (2015). *Poisson-noise removal from HR-STEM via periodic
  block matching.* Adv. Struct. Chem. Imaging 1, 3.
  [10.1186/s40679-015-0004-8](https://doi.org/10.1186/s40679-015-0004-8)
- Lobato, I., Friedrich, T. & Van Aert, S. (2024). *Deep CNNs to restore
  single-shot electron-microscopy images.* npj Comput. Mater. 10, 10.
  [10.1038/s41524-023-01188-0](https://doi.org/10.1038/s41524-023-01188-0)
- Wang, F. et al. (2020). *Noise2Atom: unsupervised denoising for STEM* —
  documents the exact failure modes we guard against (false atoms from
  background overfitting). Appl. Microsc. 50, 23.
  [10.1186/s42649-020-00041-8](https://doi.org/10.1186/s42649-020-00041-8)
- Lee, S. et al. (2026). *AI-assisted atomic-scale analysis in STEM images.*
  J. Anal. Sci. Technol. 17, 35.
  [10.1186/s40543-026-00558-9](https://doi.org/10.1186/s40543-026-00558-9) —
  PDF `documentos/referencias/s40543-026-00558-9.pdf`.

**Detection with deep learning**

- Lin, Y. et al. (2023). *AtomID-Net: multiscale detection from low-SNR TEM.*
  Small Sci. 3(8), 2300031.
  [10.1002/smsc.202300031](https://doi.org/10.1002/smsc.202300031)
- Lin, R. et al. (2021). *TEMImageNet & AtomSegNet.* Sci. Rep. 11, 5386.
  [10.1038/s41598-021-84499-w](https://doi.org/10.1038/s41598-021-84499-w)

**Matching (our Hungarian ≤2 px assignment)**

- Kuhn, H. W. (1955). *The Hungarian method for the assignment problem.*
  [10.1002/nav.3800020109](https://doi.org/10.1002/nav.3800020109)
- Munkres, J. (1957). *Algorithms for the assignment and transportation
  problems.* [10.1137/0105003](https://doi.org/10.1137/0105003)

**Confidence, calibration and uncertainty (our conformal line + audit)**

- Angelopoulos, A. N. & Bates, S. (2023). *Conformal prediction: a gentle
  introduction.* Found. Trends ML 16(4–5), 494–591. —
  statistical guarantee behind `src/confstem/`.
  [10.1561/2200000101](https://doi.org/10.1561/2200000101)
- Guo, C. et al. (2017). *On calibration of modern neural networks.* ICML. —
  why raw network confidence is miscalibrated.
  [10.48550/arXiv.1706.04599](https://doi.org/10.48550/arXiv.1706.04599)
- Nomura, Y. et al. (2024). *Bayesian inference of atomic-column positions in
  STEM.* Microscopy 73, 481–487.
  [10.1093/jmicro/dfae025](https://doi.org/10.1093/jmicro/dfae025)
- Guo, Y. et al. (2021). *Defect detection via unsupervised learning with
  translational invariance* (OCSVM + Patterson function) — basis of the
  `src/trustatoms/audit.py` phantom-atom check. npj Comput. Mater. 7, 180.
  [10.1038/s41524-021-00642-1](https://doi.org/10.1038/s41524-021-00642-1)

**Synthetic data and transfer**

- Rangel DaCosta, L. et al. (2024). *A robust synthetic-data framework for ML in
  HRTEM.* npj Comput. Mater. 10, 165.
  [10.1038/s41524-024-01336-0](https://doi.org/10.1038/s41524-024-01336-0)

A condensed internal STEM physics guide the team used is kept at
`documentos/referencias/Microscopía STEM.pdf` (Spanish, archive material).

## Submissions

Deliverables required by the official
[Hackathon Submissions](https://kaliningroup.github.io/mic_hackathon_3/submissions/)
page (video ~2 min · 1–2 page summary · public code link) are tracked in
[`submissions/README.md`](submissions/README.md).

## Team

Diego Hernan Loza Fernandez · Félix Ugarte Cejas · José Omar Arzabe Maure ·
José Luis Fernández Miranda · Laura Andrea Nina Peñaloza ·
Nancy Ninoska Tapias Pozo · Oscar Contreras Carrasco · Sergio Cespedes Montaño
