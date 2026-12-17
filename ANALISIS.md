# Análisis de la solución — Reto 1.18 "Can we trust the atoms?"

> Resumen en español para el equipo. El informe técnico completo (en inglés,
> por la norma del repo) está en
> [`docs/analysis/solution-completeness.md`](docs/analysis/solution-completeness.md).
> Rama: `analisis-extra` · Fecha: 2026-12-17.

## Veredicto

**La solución de código está completa, corre y es competitiva.** Se verificó de
punta a punta ejecutando el método con el **evaluador oficial** (`atoms_challenge`)
sobre 288 imágenes de validación held-out. Lo único que falta no es código, son
dos entregables de la submission (**video** y **resumen 1–2 págs en inglés**) y,
idealmente, una corrida oficial sobre las imágenes **experimentales** reales.

## Qué es la solución

Tres líneas, todas presentes en el repo:

1. **`reunion/method/`** — el método final `predict(image)`: foto cruda →
   denoiser Restormer (3,0 M parámetros) → **buscador oficial sin tocar** →
   chequeo de evidencia sobre la foto cruda → confianza por átomo y por imagen,
   cada átomo marcado verde/rojo. **Esta es la pieza que resuelve el reto.**
2. **`src/trustatoms/`** — experimentos del notebook 01 (ResUNet + NAFNet en la
   escalera de ruido + auditoría de detecciones).
3. **`src/confstem/`** — confianza conformal con garantía estadística.

## Lo verificado (evaluador oficial, 288 imgs, 24 escenas)

| Método | F1 | Error px | Inventados | Perdidos |
|---|---|---|---|---|
| Cruda | 0,857 | 0,730 | 4672 | 1416 |
| Gaussiano (baseline) | 0,956 | 0,452 | 158 | 1519 |
| **Nuestro** | **0,985** | **0,310** | **119** | **465** |

- Gana al Gaussiano por **+0,029 F1 (IC 95% 0,019–0,042)** → mejora real, no empate.
- Mejora **a la vez** detección y error (no es el truco de "mejor error perdiendo
  átomos difíciles" que el reto advierte).
- **Confianza funciona**: verdes 99,97% correctos; rojos concentran los no fiables;
  las imágenes sin ruido medible se marcan rojas por defecto.
- **Figura de 4 paneles** (original / realzada / referencia-vs-predicción /
  regiones no fiables) con un fallo marcado — entregable #4 del reto.

Evidencia commiteada en
[`resultados/official_eval_validation/`](resultados/official_eval_validation/).

## Checklist del reto "What to submit"

| # | Requisito | Estado |
|---|---|---|
| 1 | Método ejecutable + entorno + datos declarados | ✅ |
| 2 | Coordenadas + confianza en el CSV oficial | ✅ verificado |
| 3 | Métricas full-coverage + fiabilidad vs cobertura | ✅ verificado |
| 4 | Figura con un fallo | ✅ verificado |
| 5 | Interpretación científica | ⚠️ existe en español; falta el resumen EN |

## Checklist del formulario de la hackathon

| Entregable | Estado |
|---|---|
| Enlace público al código + README | ✅ (commit fijado en `submissions/`) |
| Video ~2 min | ⏳ pendiente |
| Resumen 1–2 págs (inglés) | ⏳ pendiente |
| Todas las soluciones en una submission | ✅ |

## Huecos (por importancia)

1. **Falta una corrida oficial sobre las imágenes experimentales reales**
   (Pt/CeO₂, BiFeO₃). Hoy la transferencia a imagen real descansa solo en el
   `reunion/resultados/leaderboard.csv` (hecho con `banco.py`, no con el
   evaluador oficial). Es el número más valioso que falta.
2. El `leaderboard.csv` usa un evaluador distinto al oficial (receta de ruido
   propia): legítimo, pero no se lee como F1 oficial.
3. **Video** y **resumen EN** son los únicos bloqueadores duros del formulario.
4. Menor y ya resuelto: `einops` faltaba en `requirements.txt` (añadido); el
   notebook 01 conserva el número ResUNet duplicado (documentado).

## Conclusión

Como entrega de **código** la solución está completa y es competitiva: gana a
los dos baselines en detección y error con margen significativo, trae una
confianza calibrada que funciona, y emite todos los artefactos que el evaluador
espera. Para cerrar la submission faltan el **video**, el **resumen 1–2 págs en
inglés** y, deseable, una **corrida oficial sobre las experimentales**.
