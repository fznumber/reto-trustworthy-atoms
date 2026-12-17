# Por qué AtomDuo: elección de red, receta y modelo dual

Para Oscar (resumen de 2 páginas) y para el jurado. Todas las cifras salen de nuestro banco de **validación**, con el **buscador y el evaluador oficiales** (umbral 0,25). Las del test final están en `final_results/` y no se usaron para elegir.

**Columnas de las tablas:**
- **Reto:** F1 en 1152 imágenes sintéticas de validación (`ladder`). 1 es perfecto.
- **Error:** distancia media al centro real, en píxeles.
- **Realista:** las mismas escenas con nuestro ruido parecido al real (conteo de electrones, rastro horizontal de barrido, fondo). Se parece al ruido con el que entrenamos, así que nos favorece.
- **`in_situ`:** F1 en la serie real más ruidosa, sin etiquetas. La referencia es aproximada: el buscador oficial sobre el promedio de tomas vecinas.
- **Repinta:** porcentaje de columnas borradas a propósito que el método vuelve a dibujar. Más bajo es mejor.

Casi todo es una sola semilla; diferencias menores que 0,003 pueden ser azar.

## Mensaje en tres líneas
1. **La receta pesa más que la red.** Con la misma ResUNet, nuestra receta sube el F1 realista de 0,778 a 0,972.
2. **Restormer gana por poco, pero gana donde importa:** es la mejor en ruido real (`in_situ` 0,669 frente a 0,616 o menos).
3. **Dos redes, porque cada una falla en un sitio distinto.** La que limpia resiste el ruido real; la que localiza ubica mejor. El repintado no se arregla con la arquitectura, sino entrenando contra él.

## Tabla 1. Misma receta, distinta red
| Red | Reto | Error px | Realista | `in_situ` | Tiempo de entrenamiento |
|---|---:|---:|---:|---:|---:|
| **Restormer** (Zamir et al., CVPR 2022) | **0,988** | 0,316 | **0,975** | **0,669** | 51 min |
| KBNet | **0,988** | 0,329 | 0,965 | 0,567 | |
| ResUNet | 0,986 | **0,313** | 0,973 | 0,616 | **11 min** |
| NAFNet | 0,986 | 0,319 | 0,965 | 0,486 | |
| U-Net | 0,977 | 0,332 | 0,961 | 0,572 | |
| MambaIR | 0,970 | 0,318 | 0,967 | 0,621 | |
| *Gaussiano oficial (sin red)* | *0,960* | *0,459* | *0,709* | *0,310* | |

**Por qué Restormer:** empata o gana en sintéticas y es la mejor en la serie real más ruidosa, que es donde limpiar hace falta. Su atención mira la imagen entera, no solo un vecindario, y una red cristalina se repite en toda la imagen. La ResUNet entrena casi cinco veces más rápido: la usamos para probar ideas.

Una segunda semilla repite el resultado: Restormer 0,989 / 0,973 / 0,651; ResUNet 0,985 / 0,972 / 0,613.

## Tabla 2. Misma red, receta básica frente a nuestra receta
| Red y entrenamiento | Reto | Realista | `in_situ` | Repinta (sintético) |
|---|---:|---:|---:|---:|
| ResUNet, receta básica (99 pares del reto, L1 suave + bordes) | 0,966 | 0,778 | 0,344 | **4 %** |
| ResUNet, 6000 escenas con la misma pérdida | 0,978 | 0,791 | 0,300 | 10 % |
| **ResUNet, nuestra receta completa** | **0,985** | **0,972** | **0,616** | 18 % |
| NAFNet, receta básica | 0,968 | 0,731 | 0,308 | 8 % |
| NAFNet, solo L1 con nuestras escenas | 0,980 | 0,780 | | 8 % |
| **NAFNet, nuestra receta** | **0,986** | **0,969** | **0,494** | 19 % |

**Lectura:**
- Más imágenes no bastan (0,778 → 0,791). Lo que sube el F1 realista es el ruido realista y la pérdida por átomos.
- El precio es que la red aprende a completar el patrón y repinta más. Por eso hacen falta la Tabla 4 y la marca verde/roja.
- En la serie real más limpia (`grain`) la receta básica gana: 0,975 frente a 0,960. Con poco ruido, limpiar no ayuda.

## Tabla 3. Qué aporta cada mejora de la receta
Medidas en orden, cada una sobre la red que usábamos en ese momento. **No se suman entre sí.**

| # | Mejora | Qué cambia | Efecto medido |
|---|---|---|---|
| 1 | **Pérdida por átomos** | Además de parecerse a la imagen limpia (L1), castiga perder, inventar y mover columnas | Realista 0,780 → 0,944; repinta más (8 → 16 %) |
| 2 | **Entrenar con defectos** | Quita y mueve columnas en el 80 % de las escenas | Repinta 54 → 21 % |
| 3 | **Ruido realista** | Conteo de electrones, rastro horizontal de barrido y fondo, medidos en series reales | Realista 0,944 → 0,958 |
| 4 | **Peso bajo de la pérdida por átomos** (0,03) | Menos presión por dibujar columnas | Reto 0,982 → 0,985; repinta 24 → 21 % |
| 5 | **Lacunaridad en la pérdida** (Dr. Arzabe) | La imagen limpia debe repartir sus huecos como la original | Realista +0,011 (2 semillas) |
| 6 | **Restormer** en lugar de NAFNet | Atención sobre toda la imagen | Realista 0,969 → 0,978 |
| 7 | **Mitad del entrenamiento sin rastro** | Que la red no confunda grano parejo con columnas | Reto 0,979 → 0,988; `in_situ` 0,633 → 0,674 |
| 8 | **Tomas reales sin etiquetas** | Ajuste fino con tomas de `in_situ` y `grain` | `in_situ` no vista 0,668 → 0,732 |
| 9 | **Columnas borradas en tomas reales** | Se borran columnas a mano y se castiga redibujarlas | Repinta en `particle_1` (nunca usada) 70 → 12 % |
| 10 | **Revisión con la imagen cruda** | 20 señales por columna dan una probabilidad; verde o rojo, nunca borra | En 288 pruebas, 43 columnas repintadas; solo 2 quedan en verde |

**Probado y descartado:** promediar varias redes del mismo tipo, dimensión fractal (ubica peor), FRC, distancia entre vecinos, PCA y BM3D (fallan con ruido real), escenas 3D (solo para visualizar), mapa de ediciones (anexo) y huecos de Delaunay (precisión 0,7 %).

## Tabla 4. Por qué dos redes
| | Limpia sola | Localiza sola (mapa) | Promedio de las dos, sin el paso 9 | **AtomDuo** (promedio + paso 9) |
|---|---:|---:|---:|---:|
| Reto | 0,988 | 0,989 | **0,992** | **0,992** |
| Error px | 0,316 | **0,264** | 0,275 | 0,273 |
| Realista | 0,975 | 0,962 | **0,976** | 0,975 |
| `in_situ` | 0,669 | 0,479 | 0,688 † | 0,687 † |
| Repinta en `particle_1` (real, nunca usada) | 63 % | 59 % | 70 % | **12 %** |

† Vio otras tomas de esa serie, sin etiquetas.

**Cómo se combinan:** las dos salidas se normalizan y se **promedian píxel a píxel, mitad y mitad**. Esa imagen pasa al buscador oficial, sin cambios.

**Lectura:**
- **La red que localiza ubica mejor** (0,264 frente a 0,316 px): va directo a la posición, sin reconstruir intensidades. Pero se cae con ruido real (`in_situ` 0,479).
- **La red que limpia resiste el ruido real**, pero ubica peor.
- **El promedio toma lo mejor de cada una:** el F1 más alto, casi la precisión del mapa y la robustez de la limpia.
- **El promedio no arregla el repintado** (70 %). Lo arregla el paso 9, entrenar contra él: 12 %, por debajo del gaussiano (18 %).

**Cautela:** el borrado del entrenamiento y el de la prueba se parecen, así que parte de la mejora puede ser que la red reconozca el truco. En BiFeO3, con otro tipo de borrado, mejora menos: 73 → 47 %.

## Referencias frente a modelos publicados
| Modelo | Reto | Realista | Repinta (sintético) |
|---|---:|---:|---:|
| U-Net de los autores del dataset | **0,992** | 0,754 | 36 % |
| AtomSegNet (publicado, afinado) | 0,991 | 0,840 | 32 % |
| **AtomDuo** | **0,992** | **0,975** | **10 %** |

Los modelos publicados igualan a AtomDuo en las sintéticas del reto, pero caen con ruido parecido al real y repintan tres veces más.

**Fuentes:** `docs/reto_1.18_leaderboard.md` (72 modelos), `docs/reto_1.18_unificacion.md` §5 y §7, `docs/reto_1.18_mapa_y_fisica.md` §8, `entrega/WRITEUP.md` §5 y `entrega/validation_results/erased_columns_bench.csv`.
