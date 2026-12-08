# Resultados

Modelo: **MLP** (`src/train_mlp.py`) sobre los vectores de la persona que saca **MediaPipe Pose heavy**.

**Métrica:** F1 macro (promedio del F1 de cada clase; 1 = perfecto). Se usa en lugar de la exactitud porque hay
2-3 veces más muestras "mal hecho" que "bien hecho": un modelo que siempre dice "mal hecho" tendría ~70 % de
exactitud pero F1 macro ~0.43.

**Validación:** cruzada separando por **persona** (las muestras de una persona nunca están a la vez en
entrenamiento y prueba): con 5 personas, se entrena con 4 y se prueba con la quinta, 5 veces.

**Datos:** dataset propio grabado con la cámara fija de lado (`src/grabar.py`), ventanas de 2 s (30 cuadros).

| Ejercicio | Personas | Videos | Muestras (ventanas) |
|---|---|---|---|
| Lagartija | | | |
| Sentadilla | | | |
| Plancha | | | |

(El conteo real lo imprime `extract_features.py`; el paso 4 del notebook arma esta tabla.)

## Bien hecho / mal hecho

> Pendiente: grabar el dataset, correr `notebooks/entrenar_colab.ipynb` y copiar aquí `results/resultados_label.csv`.

| MLP | Lagartija | Sentadilla | Plancha |
|---|---|---|---|
| Vectores de MediaPipe (ángulos + posición 2D) | | | |
| Solo ángulos (experimento) | | | |

## Qué error es

| MLP | Lagartija (4 clases) | Sentadilla (4 clases) | Plancha (3 clases) |
|---|---|---|---|
| Vectores de MediaPipe | | | |

Al azar sería 0.25 / 0.25 / 0.33.

## Qué hace que la MLP funcione

- **Pesos por clase.** Sin compensar el desbalance, una MLP casi nunca predice "bien hecho" (en pruebas solo lo
  decía en el 6-9 % de las muestras, cuando en realidad son el 26-33 %).
- **Coordenadas además de ángulos.** Con solo los ángulos la red tiene muy poca información; las posiciones de las
  articulaciones le dan la postura completa.
- **Normalización por tamaño del cuerpo, aumento de datos (lado izquierdo↔derecho, ruido), L2, dropout y early stopping** para que
  no memorice personas.

## Limitaciones

1. **Pocas personas** (el equipo): la MLP puede funcionar peor con alguien de complexión o forma de moverse muy
   distinta. La validación por persona mide justo eso.
2. **De lado, el brazo y la pierna del lado lejano quedan tapados**; MediaPipe los estima (su visibilidad baja lo
   indica y la MLP la recibe).
3. **"Espalda curva" no se mide directamente**: MediaPipe no da puntos de la columna, solo hombros y caderas.
4. Las ventanas heredan la etiqueta de todo el video: en una toma "mal hecho" puede haber ventanas que se ven bien.
