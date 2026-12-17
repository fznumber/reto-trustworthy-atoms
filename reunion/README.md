# Reto 1.18: código común del equipo
Los notebooks solo llaman a los `.py`. Así tres personas pueden trabajar a la vez sin pisarse.

| Archivo | Qué es |
|---|---|
| `modelo_equipo.ipynb` | Probar el modelo, la tabla y tu idea |
| `redes.py`, `redes_unet.py` | Redes: una línea por red nueva |
| `receta.py` | Ruido, defectos y loss |
| `banco.py` | La tabla común. **Cambiarla obliga a medir todo de nuevo** |
| `method/` | Método final: `predict(image)` con confianza |
| `datos/` | 24 escenas para medir y 1500 para entrenar |
| `resultados/` | Tablas |


**Datos:** ParticleLocSeg, Eliasson y Erni, 2024, [Zenodo](https://doi.org/10.5281/zenodo.10887716), CC BY 4.0; convertidos a NPZ y recortados. **Código:** MIT. **Restormer:** MIT, ver `method/third_party/`.
