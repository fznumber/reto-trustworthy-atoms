# Can we trust the atoms?
Entry of **Team Tilcayos** for challenge 1.18 of the *Machine Learning for Microscopy Hackathon 3* (2026).

**Question.** Does cleaning a STEM image improve the measured positions of atomic columns, and can we tell when it fails?

**Short answer.** Cleaning helps when there is noise, and the gain grows with the noise; on an already clean image a simple blur can still win. Our method, **AtomDuo**, cleans the image with two small networks, finds columns with the **unmodified official finder**, and then goes back to the **raw** image to check each one: **green** if it is likely real and the raw image supports it, **red** if someone should look at it. No atom is ever deleted. The checks work well on synthetic images and much less on real ones, and we report both.

| Read | What it is |
|---|---|
| [SUMMARY.md](SUMMARY.md) | Project summary, 2 pages |
| [WRITEUP.md](WRITEUP.md) | Full report: method, every result we win and lose, physics, what the data do not show, how we kept the test honest |
| [submission.ipynb](submission.ipynb) | The whole entry, start to finish, in one notebook |
| [submissions/](submissions/) | What the hackathon form asks for |

## Results at a glance
`ladder` validation, 1152 synthetic images, same official finder for every input (`validation_results/`):

| Input to the finder | F1 (95 % interval) | Position error | Invented | Missed |
|---|---:|---:|---:|---:|
| Raw | 0.830 (0.807–0.850) | 0.737 px | 21 836 | 4899 |
| Gaussian blur (official baseline) | 0.960 (0.950–0.968) | 0.459 px | 716 | 4775 |
| **AtomDuo** | **0.992 (0.988–0.996)** | **0.273 px** | **386** | **721** |

These images were also used to choose the method. The final test sets (synthetic test, 10 experimental images, Wei) are evaluated once, after freezing: see `WRITEUP.md`, section 6.

## How it works
```
raw image -> AtomDuo -> official atom finder (unmodified) -> checks on the RAW image -> green / red
```
1. **AtomDuo.** Two small Restormers (3.0 M parameters each) see the same raw image. One returns a cleaned image; the other returns a heatmap with one identical spot per column. Their normalised outputs are averaged.
2. **Training.** `training` images with simulated noise that imitates the real one (Poisson counting, read noise, background grain and the horizontal scan trace we measured on real series). The loss penalises lost, invented and moved columns. Both networks were then fine-tuned on **unlabelled** real frames where we erased columns by hand, penalising any column drawn back.
3. **Official finder**, unmodified, so any difference comes from the image it receives.
4. **Checks.** Raw-image support `z` plus 19 other signals, combined by small decision trees into a confidence `p` per atom. Green needs p ≥ 0.9 and z ≥ 1 (a screening threshold, not a detectability criterion). The image confidence is the average of `p`.

## Use it
```python
from method import predict

p = predict(image)      # any 2D array
p.xy                    # column positions in pixels, (column, row)
p.confidence            # one value per atom, 0 to 1 (on real images: a ranking, not a probability)
p.image_confidence      # one value per image
p.green                 # True = green, False = red
p.checkable             # False: too few electrons to check anything, every atom is red
```

## Run it
**Notebook (Google Colab or local).** Open `submission.ipynb` and choose *Run all*. It downloads `method_and_weights.zip` from this repository and the public data, writes the CSV files, scores them with the official evaluator, and draws the tables and the figure. A GPU is optional (about 0.4 s per image on a GPU).

**Command line.** From the repository root, with Python 3.10 or newer:
```bash
pip install -r requirements.txt
python -m atoms_challenge.cli download --kind ladder --allow-large
python -m atoms_challenge.cli prepare --kind ladder --allow-large --source data/raw/simulated_SSIM_test_set.pkl --max-scenes 30 --out data/prepared/ladder-30
python -m method --data data/prepared/ladder-30 --split validation --out outputs/validation
python -m atoms_challenge.cli evaluate --data data/prepared/ladder-30 --split validation --predictions outputs/validation/predictions_ours.csv --out outputs/rescored
```

## What is in this repository
| Path | Content |
|---|---|
| `method/` | The method. `pipeline.py` holds `predict`; `network.py` AtomDuo; `evidence.py` the raw-image check; `signals.py`, `trees.py` and `confidence.py` the confidence; `report.py` the tables and the figure |
| `weights/` | The two AtomDuo networks (12 MB each) and the trained confidence (64 kB, plain NumPy arrays) |
| `method_and_weights.zip` | `method/` and `weights/` in one file, for the notebook |
| `submission.ipynb` | The whole entry, start to finish |
| `run_final.py` | The single final evaluation, as run on our cloud account (the bucket is read from `RESULTS_BUCKET`) |
| `validation_results/` | Validation rehearsal: scores, noise levels, coverage, flags, what cleaning changed, confidence summary |
| `figures/` | Figures used in the summary and the report |
| `submissions/` | Hackathon deliverables: summary, video script, final predictions |
| `annex/denoising_audit/` | Separate earlier line by a teammate, not part of the method: ResUNet/NAFNet denoisers and a per-image audit (notebook 01), with its own README |
| `annex/conformal_confidence/` | Separate line by a teammate, not part of the method: conformal risk control for the image confidence, with its own README |
| `SUMMARY.md`, `WRITEUP.md`, `VIDEO_SCRIPT.md` | Summary, full report, video script |

## Output files
| File | Content |
|---|---|
| `predictions_ours.csv` | Challenge format: `image_id,x,y,confidence,image_confidence`, every image included |
| `predictions_raw.csv`, `predictions_gaussian.csv` | The two official baselines, same finder |
| `atom_flags.csv` | Each atom with its evidence `z`, green or red, and whether it was correct |
| `table_*.csv`, `figure.png` | Scores, coverage, noise levels, what cleaning changed, flags, figure |

## Data and models we used
| Source | Use | License |
|---|---|---|
| [ParticleLocSeg](https://doi.org/10.5281/zenodo.10887716) `training` set | Training: the 6000 least noisy of 10 000 images | CC BY 4.0 |
| ParticleLocSeg `ladder` validation split | Choosing the method and training the confidence | CC BY 4.0 |
| ParticleLocSeg unlabelled real series (`in_situ`, `grain_boundary`, `particle_1`) | Measuring real noise; fine-tuning against repainting (`in_situ` frames 0–109, `grain_boundary` frames 0–15, no labels); `particle_1` only as a control | CC BY 4.0 |
| ParticleLocSeg `ladder` test split and 10 `experimental` images | Final evaluation | CC BY 4.0 |
| [Wei benchmark](https://doi.org/10.18126/E73H-3W6N) | Final evaluation | CC BY 4.0 |
| [BiFeO3 STEM image](https://zenodo.org/records/4555979) | Development test on another material | CC BY 4.0 |
| U-Net from the ParticleLocSeg authors and their fine-tuned AtomSegNet | Comparison only; not included | Weights: CC BY 4.0. The authors' code has no license, so we do not redistribute it |
| [Restormer](https://github.com/swz30/Restormer) code | Network architecture, unmodified, trained from scratch by us | MIT, copy in `method/third_party/` |
| BM3D Python package | Comparison only; **not part of the method** | Non-commercial use |
| [Challenge starter](https://github.com/DL4EM/michack3-trustworthy-atoms) | Finder and evaluator, unmodified, commit `cd3a286` | MIT |

We changed the format of the ParticleLocSeg data (pickle to NPZ, coordinate order) with the official starter, and added noise to it for training.

## License
Our code and trained weights: [MIT](LICENSE). The sources in the table keep their own licenses.

## Team
Diego Hernan Loza Fernandez, Félix Ugarte Cejas, José Omar Arzabe Maure, José Luis Fernández Miranda, Laura Andrea Nina Peñaloza, Nancy Ninoska Tapias Pozo, Oscar Contreras Carrasco, Sergio Cespedes Montaño. Affiliations: TBD.
