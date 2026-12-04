# Resultados

Corrida del 3 de diciembre de 2026 en Google Colab (`notebooks/entrenar_colab.ipynb`), con los 1,943 clips de
QEVD-FIT-300K. Las tablas completas, gráficas, reportes y modelos están en la carpeta `resultados_colab/` del Drive
del equipo (no en este repo: salen de QEVD y el repo es público).

**Métrica:** F1 macro (promedio del F1 de cada clase; 1 = perfecto). Se usa en lugar de la exactitud porque
las clases están desbalanceadas: un modelo que dice "incorrecta" siempre tiene ~70 % de exactitud y F1 macro ~0.43.

**Validación:** cruzada de 5 folds separando por clip (las ventanas de un mismo video nunca están a la vez en
entrenamiento y prueba). Datos: 6,612 ventanas de 2 s (lagartija 1,912 · sentadilla 2,786 · plancha 1,914).

## Requisito de la práctica: MLP

La práctica pide **solo MLP**. La MLP de la primera corrida salió de las peores (0.51 / 0.60 / 0.54) por un
problema de desbalance: hay 2-3 veces más ventanas "incorrecta" que "correcta" y `MLPClassifier` no compensa eso, así
que solo predecía "correcta" en el 6-9 % de las ventanas (en realidad son el 26-33 %).

| MLP | Lagartija | Sentadilla | Plancha |
|---|---|---|---|
| scikit-learn, sin balancear (1a corrida) | 0.513 | 0.599 | 0.539 |
| scikit-learn, **balanceada** (medido el 4 dic con el mismo `features.csv`) | 0.640 | 0.618 | 0.598 |
| Keras con vectores de MediaPipe (`train_mlp.py`) | *por correr en Colab* | | |

`train_mlp.py` es ahora el modelo principal: recibe los vectores de MediaPipe de la ventana (ángulos + coordenadas
3D normalizadas por el torso), usa pesos por clase, aumento de datos (espejo y giro), L2, dropout y early stopping.
Falta correrlo con los datos reales (necesita `secuencias.npz`, que está en el Drive).

## Comparación con otros modelos (primera corrida)

### Correcta / incorrecta

| Modelo | Lagartija | Sentadilla | Plancha |
|---|---|---|---|
| Regresión logística | 0.606 | 0.598 | 0.594 |
| K-NN (k=7) | 0.590 | 0.607 | 0.569 |
| SVM (kernel RBF) | 0.436 | 0.429 | 0.441 |
| Random Forest | 0.587 | 0.613 | 0.557 |
| Gradient Boosting | 0.605 | **0.640** | 0.587 |
| Red neuronal MLP | 0.513 | 0.599 | 0.539 |
| CNN 1D (ángulos por cuadro) | 0.616 | 0.627 | 0.601 |
| CNN 1D + coordenadas 3D | **0.732** | 0.628 | **0.607** |

### Qué error es (multiclase)

Clases: lagartija 4 (correcta, cadera alta, cadera caída, no baja); sentadilla 4 (correcta, espalda curva, poca
profundidad, rodillas adelante); plancha 3 (correcta, cadera alta, cadera caída). Al azar: 0.25 / 0.25 / 0.33.

| Modelo | Lagartija | Sentadilla | Plancha |
|---|---|---|---|
| Regresión logística | 0.512 | 0.573 | **0.601** |
| K-NN (k=7) | 0.483 | 0.529 | 0.548 |
| SVM (kernel RBF) | 0.527 | 0.592 | 0.600 |
| Random Forest | **0.533** | **0.596** | 0.558 |
| Gradient Boosting | 0.504 | 0.580 | 0.549 |
| Red neuronal MLP | 0.503 | 0.560 | 0.586 |
| CNN 1D (ángulos por cuadro) | 0.512 | 0.554 | 0.580 |

## Modelos de la demo

Para la práctica: `<ejercicio>_mlp.keras` + `<ejercicio>_mlp_errores.keras` (TIPO = 'mlp' en el notebook).
La tabla siguiente es la elección con todos los modelos, solo como referencia.

### Mejor modelo de la comparación

| Ejercicio | Correcta / incorrecta | Tipo de error |
|---|---|---|
| Lagartija | CNN 1D + coordenadas (`lagartija_cnn_completa.keras`) | Random Forest (`lagartija_errores.joblib`) |
| Sentadilla | Gradient Boosting (`sentadilla_mejor.joblib`) | Random Forest (`sentadilla_errores.joblib`) |
| Plancha | CNN 1D + coordenadas (`plancha_cnn_completa.keras`) | Regresión logística (`plancha_errores.joblib`) |

`python src/predict_realtime.py --exercise <ejercicio> --model auto` (o `TIPO = 'auto'` en el notebook) los elige
solos a partir de `results/comparacion_*.csv`.

## Lectura de los resultados

- **Las CNN ganan o empatan en los tres ejercicios** en correcta/incorrecta. El salto grande es la CNN con
  coordenadas en lagartija (0.61 → 0.73; 78 % de exactitud).
- **Lo difícil es reconocer la forma correcta.** En plancha, el modelo casi no confunde cadera alta con cadera caída
  (40 y 65 de ~630 casos), pero confunde las planchas correctas con errores y al revés. En sentadilla, la clase
  `correcta` es la de menor F1 (0.43 en la CNN).
- **La SVM queda en ~0.43** porque predice casi todo como la clase mayoritaria; su exactitud (~0.74) engaña.
- **El tipo de error queda muy por encima del azar** (0.53–0.60 contra 0.25–0.33).
- **Ensembles:** se probó promediar Regresión logística + Gradient Boosting + Random Forest (y variantes con umbral
  ajustado y voto por video). Mejoran solo 0.01–0.03: todos los modelos clásicos ven los mismos ~25 números por
  ventana y se equivocan en los mismos casos. Lo que más subió el desempeño fue darle más información a la red
  (coordenadas), no combinar modelos.

## Limitaciones

1. **QEVD está grabado de frente**: en plancha y lagartija la cabeza y el torso tapan cadera, rodillas y tobillos,
   así que MediaPipe estima esos puntos en lugar de verlos. Por eso los features son 3D, pero aun así es la
   principal fuente de error.
2. **Los clips no dicen quién es la persona.** La validación separa por clip, no por persona: si alguien aparece en
   varios clips, las métricas pueden salir optimistas. Esto afecta sobre todo a la CNN con coordenadas, que podría
   reconocer la complexión de una persona. La prueba honesta es con personas nuevas (el equipo en la webcam).
3. **"Espalda curva" no se mide directamente**: MediaPipe no da puntos de la columna, solo hombro y cadera.
4. Las ventanas heredan la etiqueta de todo el clip: en un clip "incorrecto" puede haber ventanas que se ven bien.
