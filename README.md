# reto-trustworthy-atoms — Documentos de investigación del equipo

Documentos de investigación del equipo sobre el **reto 1.18 "Can we trust the atoms?"**
(Hackathon *Machine Learning for Microscopy 3*, 2026, Forschungszentrum Jülich,
líder de reto: Bashir Kazimi).

> El código y la solución del reto viven en el repositorio canónico:
> **https://github.com/fznumber/tilcayos-trustworthy-atoms**
> Este repositorio reúne únicamente la documentación de investigación.

## Contenido

### `documentos/informes/` — Informes del equipo

| Archivo | Descripción | Autor |
|---|---|---|
| `informe_dimension_fractal_reto_1_18.docx` | Informe estratégico: innovación y viabilidad de la dimensión fractal en el reto 1.18. Validación de fidelidad atómica, detección de artefactos y calibración de incertidumbre espacial en STEM. | José Omar Arzabe Maure (con ayuda de Gemini Notebook) |
| `informe_tecnico_dimension_fractal_reto_1_18.docx` | Informe técnico: estrategia metodológica basada en dimensión fractal. Flujo de 4 etapas (baseline + Differential Box-Counting, denoising + espectro Log-Gabor SSR, emparejamiento Húngaro ≤ 2 px, capa de confianza con inferencia bayesiana y predicción conformal), con código Python por etapa y referencias bibliográficas. | Equipo |

### `documentos/referencias/` — Papers de referencia

| Archivo | Referencia |
|---|---|
| `microstructures5029_down.pdf` | Zhao et al., *STEMax_PF: accurate and fast peak-finding for atom quantitative analysis*, Microstructures (OAE Publishing, 2025). |
| `s40543-026-00558-9.pdf` | Lee et al., *AI-assisted atomic-scale analysis in STEM images*, Journal of Analytical Science and Technology 17:35 (2026). DOI: 10.1186/s40543-026-00558-9. |

## Verificación de integridad

```bash
sha256sum -c documentos/MANIFEST.sha256
```

## Licencia de los materiales

Los informes son creación del equipo. Los papers de referencia se distribuyen
según la licencia de su editorial (ambos de acceso abierto / Open Access).
Los datos del reto (ParticleLocSeg) son de Henrik Eliasson, Zenodo
(2024), DOI <https://doi.org/10.5281/zenodo.10887716>, CC BY 4.0.
