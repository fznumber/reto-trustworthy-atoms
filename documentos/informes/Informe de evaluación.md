# Informe de evaluación: método Trustworthy Atoms

## 1. Contexto y objetivo del reto

El reto no premia únicamente la mejor puntuación de detección. Su objetivo es demostrar si la reducción de ruido en una imagen STEM mejora realmente la precisión de las mediciones de columnas atómicas y, sobre todo, identificar en qué situaciones los resultados dejan de ser fiables.

El equipo ya dispone de un método de detección congelado que ofrece buenos resultados. Sin embargo, existe una debilidad importante: **el mecanismo de confianza no funciona correctamente, ya que asigna puntuaciones elevadas precisamente a algunas de las imágenes con peores resultados.**

### Alcance de la revisión

No ejecuté el código del reto ni los tests, y tampoco realicé modificaciones. La revisión se limitó a operaciones de lectura:

- Consulta de archivos.
- Inspección de `git status`.
- Aplicación de filtros mediante `awk` sobre los CSV generados previamente.

Adicionalmente, a las 15:56, mientras realizaba la revisión, finalizó una ejecución sobre el conjunto completo de validación (`outputs/trustworthy-ladder-all-validation/`), cuyos resultados también se incluyen en este informe.

---

## 2. Descripción del reto

### 2.1. Objetivo técnico

La tarea consiste en:

1. Localizar las columnas atómicas en coordenadas de píxeles.
2. Comparar el rendimiento del mismo detector antes y después del realce de imagen.
3. Asignar una puntuación de confianza a cada imagen.
4. Ordenar las imágenes de mayor a menor fiabilidad.

### 2.2. Conjuntos de datos

El reto proporciona dos conjuntos principales:

- **Experimental:** 10 imágenes reales, destinadas exclusivamente a evaluación y con anotaciones aproximadas.
- **Sintético:** una escalera de 500 escenas con 12 niveles de ruido, dividida por escena en conjuntos de validación y test.

### 2.3. Criterios de evaluación

- Una detección se considera correcta si se encuentra a una distancia de 2 píxeles o menos respecto a la referencia.
- Una imagen se considera fallida cuando su puntuación F1 es inferior a 0.8.
- Los parámetros deben ajustarse exclusivamente sobre la validación sintética.
- Una vez seleccionados, los parámetros deben permanecer congelados antes de evaluar los demás conjuntos.

### 2.4. Entregables

El equipo debe presentar:

- Método ejecutable.
- CSV con las predicciones.
- Métricas que incluyan todas las imágenes.
- Curva de fiabilidad frente a cobertura, que muestre qué sucede cuando se aceptan únicamente las imágenes con mayor confianza.
- Figura que ilustre un caso de fallo, acompañada de su discusión.
- Interpretación científica breve de los resultados.

---

## 3. Estado actual del equipo

### 3.1. Método implementado

El método actual, documentado en `docs/team-method.md` e implementado en `src/atoms_challenge/trustworthy.py`, utiliza el detector proporcionado por el *starter*, con parámetros reajustados sobre 9 escenas de validación:

| Parámetro | Valor |
|---|---:|
| Sigma | 1.5 |
| Distancia mínima | 3 px |
| Umbral | 0.15 |

Adicionalmente, incorpora un mecanismo de auditoría que clasifica cada columna atómica según su comportamiento entre la imagen original y la imagen realzada:

- **Estable:** detectada en ambas vistas y mantiene su posición.
- **Movida:** detectada en ambas vistas, pero cambia de posición.
- **Ganada:** aparece en la vista realzada.
- **Perdida:** desaparece en la vista realzada.

### 3.2. Resultados comparativos

Cada celda presenta los valores de **F1 / error medio de posición**.

| Conjunto de evaluación | Crudo (starter) | Gaussiano (starter) | Propuesto |
|---|---:|---:|---:|
| Experimental (10 imágenes) | 0.944 / 0.41 px | 0.927 / 0.26 px | **0.952 / 0.26 px** |
| Sintético test (252 imágenes) | 0.843 / 0.73 px | 0.969 / 0.45 px | **0.983 / 0.39 px** |
| Sintético validación completa (1152 imágenes) | 0.830 / 0.74 px | 0.960 / 0.46 px | **0.976 / 0.39 px** |

---

## 4. Análisis de resultados

### 4.1. Rendimiento de detección

La detección presenta buenos resultados, aunque las mejoras son relativamente modestas.

El método propuesto supera a los dos métodos de referencia en los tres conjuntos evaluados. No obstante, esta mejora se debe principalmente al reajuste de parámetros y no a la incorporación de un detector completamente nuevo.

Un aspecto que merece atención es que el óptimo encontrado quedó en el límite de la rejilla de búsqueda utilizada.

En el conjunto experimental, el método propuesto detecta 9 columnas adicionales de un total de 702 respecto al método crudo.

Por otra parte, los tres métodos presentan entre 51 y 56 falsos positivos. En la figura generada, estos aparecen concentrados en los bordes de la imagen, donde no existen anotaciones de referencia.

### 4.2. El principal problema: la confianza está invertida

Este es el hallazgo más importante de la revisión.

El mecanismo de confianza no está identificando correctamente las imágenes menos fiables. Por el contrario, algunas de las imágenes con peores resultados reciben puntuaciones de confianza muy elevadas.

**Resultados en la validación completa:**

- Fallan 14 imágenes.
- 6 de ellas están dentro del 25 % de imágenes con mayor confianza.
- 11 se encuentran dentro de la mitad superior del ranking de confianza.
- Las cinco imágenes con peores resultados (F1 entre 0.26 y 0.53) reciben puntuaciones de confianza entre 0.82 y 0.96.

Estas puntuaciones son comparables a las asignadas a imágenes con niveles de ruido mucho menores.

**Resultados en test:**

El único fallo identificado (`ladder-00010-noise-11`, F1 = 0.50) ocupa la posición 24 entre las 252 imágenes con mayor confianza.

**Evaluación con el umbral F1 = 0.8:**

- Experimental: 0 imágenes fallidas.
- Test: 1 imagen fallida.

Por tanto, estos conjuntos ofrecen poca información para evaluar la capacidad de discriminación del mecanismo de confianza. La validación completa evidencia mucho mejor el problema.

### 4.3. Posible causa del problema

A partir de la inspección del código y de los valores obtenidos, se plantea la siguiente hipótesis:

En los niveles más elevados de ruido, la estimación de ruido utilizada por el método *starter* cae a cero.

Como consecuencia, la imagen original y la imagen realzada terminan siendo prácticamente iguales, debido a que ambas conservan los mismos picos generados por el ruido.

Esto revela un problema conceptual importante:

**Que dos vistas coincidan no significa necesariamente que ambas sean correctas.**

La similitud entre la imagen original y la realzada puede interpretarse erróneamente como estabilidad, cuando en realidad ambas pueden estar reproduciendo los mismos errores de detección.

Esta explicación es una hipótesis derivada del código y de los resultados numéricos; no se verificó mediante inspección visual de las imágenes.

### 4.4. Limitaciones de la auditoría de columnas

El mecanismo de auditoría también presenta limitaciones importantes.

Actualmente, describe mejor el comportamiento del detector sobre la imagen original que el efecto real del proceso de realce.

En el conjunto sintético, la precisión de la vista anterior al realce se encuentra entre 0.34 y 0.43.

En la validación completa:

- La vista original produce casi 100 000 falsos positivos.
- Como consecuencia, aparecen aproximadamente 100 000 columnas clasificadas como «perdidas».
- Sin embargo, el cambio neto en las columnas reales es de apenas 108.

Esto indica que el volumen de columnas clasificadas como perdidas está fuertemente condicionado por los falsos positivos del detector original.

En el conjunto experimental, el comportamiento es más limpio:

- Ninguna columna ganada.
- 26 columnas perdidas.

Por tanto, las categorías de auditoría necesitan una interpretación más cuidadosa y no deberían utilizarse directamente como indicadores de fiabilidad sin considerar la precisión de cada vista.

---

## 5. Tareas pendientes

La documentación actual todavía está incompleta.

El archivo `docs/team-method.md` recoge únicamente los resultados correspondientes a las 30 escenas de validación utilizadas inicialmente.

Falta incorporar:

1. Resultados completos del conjunto de test.
2. Resultados del conjunto experimental.
3. Discusión detallada de al menos un caso de fallo.
4. Interpretación científica de los resultados.
5. Análisis de la variación del rendimiento según la escena y el nivel de ruido.

Además, los cambios actuales todavía no están registrados en un commit.

Todo permanece sin commitear en la rama:

`feature/trustworthy-atoms`

Esto incluye también los scripts temporales identificados mediante el prefijo `tmp_*`.

---

## 6. Conclusiones y dirección recomendada

Los resultados muestran que el equipo ya cuenta con una base de detección competitiva. El método propuesto supera a los dos métodos de referencia en los tres conjuntos evaluados.

Sin embargo, el principal problema del proyecto no está en localizar las columnas atómicas, sino en determinar cuándo los resultados obtenidos son realmente fiables.

La evidencia más clara aparece en la validación completa: imágenes con puntuaciones F1 extremadamente bajas reciben niveles de confianza elevados. Esto compromete uno de los objetivos centrales del reto, que consiste precisamente en identificar las imágenes que no deberían aceptarse como mediciones fiables.

Por tanto, **el mayor margen de mejora se encuentra en el mecanismo de confianza y no en el detector de columnas atómicas.**

### Recomendación técnica

El siguiente paso debería centrarse en rediseñar el mecanismo de confianza utilizando exclusivamente el conjunto de validación.

Dado que el método actual ya fue evaluado sobre test y el conjunto experimental, cualquier modificación posterior debería:

- Evitar utilizar los resultados de test o experimentales para ajustar parámetros.
- Identificar señales de incertidumbre que permitan detectar fallos reales.
- Evitar interpretar la coincidencia entre las vistas original y realzada como evidencia suficiente de fiabilidad.
- Evaluar la capacidad de ordenar correctamente las imágenes según su rendimiento.
- Documentar el nuevo mecanismo y declararlo como una nueva versión congelada antes de realizar otra evaluación.

**Prioridad final:** conservar el método de detección actual como línea base y concentrar los esfuerzos de desarrollo en corregir la estimación de confianza. El objetivo no es únicamente detectar más columnas, sino saber cuándo las mediciones obtenidas merecen confianza y cuándo deben descartarse.
