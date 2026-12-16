# Confianza conformal para mediciones STEM — Reto 1.18 "Can we trust the atoms?"

Rama `feature/conformal-confidence` del equipo Tilcayos (ML for Microscopy 3).

## Idea

En lugar de un clasificador de fiabilidad empírico, calibramos la
`image_confidence` con **control de riesgo conformal** (*selective
prediction*): elegimos un umbral tal que

```
P(imagen fallida | aceptada) <= α   con probabilidad >= 1 − δ
```

sobre el conjunto de calibración (Clopper-Pearson exacto + corrección
Bonferroni sobre el barrido de umbrales). Es la curva
fiabilidad-vs-cobertura que pide `docs/evaluation.md`, pero con una
garantía estadística detrás en lugar de un AUROC empírico solo.

**Definición de fallo (fijada):** `F1 de imagen < 0.8`, el umbral declarado
por el starter en `evaluation.md`.

## Pipeline (sin tocar las experimentales hasta el congelado)

1. **Features por imagen, sin ground truth** (`src/confstem/features.py`):
   - `sigma_hat` (MAD del high-pass) y `rho_hat_x` (autocorrelación
     horizontal del high-pass) — estimación propia de ruido;
   - contraste de picos, densidad de detecciones;
   - **panel de vistas** (`views.py`): escalera de suavizado, perturbaciones
     de ruido con la magnitud estimada, shifts subpíxeles → persistencia y
     deriva de cada columna con el mismo detector congelado.
2. **Regresión logística** con L2 (`pipeline.py`, scipy, sin sklearn),
   ajustada solo en escenas de entrenamiento del conjunto **sintético**
   (splits agrupados por escena: train/val/calibration/test — `evaluation.md:38`).
3. **Calibración conformal** en el split de calibración
   (`conformal.py:risk_control_threshold`).
4. **Evaluación en test**: AUROC, curva riesgo-cobertura, comparación con la
   confianza baseline (mediana de prominencia local, no calibrada).

## Uso

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]" numpy scipy matplotlib pandas
# Starter del reto (detector congelado y métricas):
.venv/bin/pip install -e /ruta/a/michack3-trustworthy-atoms

# Preparar datos (sintético + experimental)
.venv/bin/python -m atoms_challenge.cli download --kind ladder --allow-large --raw-dir data/raw
.venv/bin/python -m atoms_challenge.cli download --kind experimental --raw-dir data/raw
.venv/bin/python -m atoms_challenge.cli prepare ladder --src data/raw/<ladder.pkl> --out data/prepared/ladder
.venv/bin/python -m atoms_challenge.cli prepare experimental --src data/raw/experimental_test_set.pkl --out data/prepared/experimental

# Entrenar + calibrar + evaluar (solo sintético)
.venv/bin/python -m confstem.cli run --prepared data/prepared/ladder --out outputs/confstem

# CSV de submission con image_confidence conformal
.venv/bin/python -m confstem.cli predict --config outputs/confstem/config.json \
    --prepared data/prepared/experimental --out outputs/predictions.csv

.venv/bin/pytest -q
```

## Declaraciones (evaluation.md:5)

- Datos de ajuste/calibración: solo el ladder sintético oficial del reto,
  splits agrupados por escena. **No** se usan las 10 experimentales ni su
  referencia para entrenar ni calibrar.
- Detector: baseline oficial del starter, parámetros congelados.
- Garantías conformales válidas sobre la distribución de calibración
  (sintética); en experimental se sostiene el *ranking*, no el umbral
  numérico — se declara en el informe.

## Resultados (16 dic 2026, rama `feature/conformal-confidence`)

**Ladder sintético oficial** (6000 imágenes; modelo y calibración solo en
`validation` n=1032, evaluación en `test` n=120 y `test` oficial n=4848):

| | AUROC (test oficial) | Riesgo @25% cob. | @50% | @75% |
|---|---|---|---|---|
| **confstem (conformal)** | **0.984** | **0.2%** | 0.3% | 5.6% |
| confianza baseline | 0.611 | 19.1% | 20.8% | 23.4% |

**Certificación conformal** (calibración n=228, δ=0.05, Clopper-Pearson):

| α pedido | Umbral | Aceptadas | Riesgo empír. | Cota garantizada |
|---|---|---|---|---|
| 0.10 | 0.614 | 168 (74%) | 4.2% | **7.7% ≤ 10%** ✅ |
| 0.20 | 0.540 | 185 (81%) | 10.8% | **15.3% ≤ 20%** ✅ |
| 0.30 | 0.272 | 218 (96%) | 24.3% | **29.6% ≤ 30%** ✅ |

**10 experimentales (scorer oficial, solo inferencia):** F1 0.944, error
medio 0.41 px; 0% de imágenes fallidas en TODAS las coberturas; al abstener
mejora (top-30%: F1 0.953, 0.34 px). Scores en rango 0.889–0.915 (sin
saturación tras normalizar las features de intensidad al rango percentil).

Salvedades a declarar: (1) las garantías valen sobre la distribución de
calibración sintética; en experimental se sostiene el ranking, no el umbral;
(2) las 10 experimentales no contienen ninguna imagen fallida, así que el
ranking no puede validarse ahí — la validación de fallos es sintética;
(3) las features de intensidad se normalizan al rango percentil [1,99] para
ser invariantes entre unidades sintéticas (orden 1) y experimentales (orden
10³), verificado con z-scores: todas las features estructurales quedan con
|z| < 2.1.

## Referencias

- Control de riesgo conformal / selective prediction (Angelopoulos et al.,
  im2im-UQ arXiv:2202.05265; QUTCC arXiv:2507.14760).
- Clopper & Pearson (1934) para el intervalo binomial exacto.
