# Resultados

Modelo: **MLP** (`src/train_mlp.py`) sobre los vectores de la persona que saca **MediaPipe Pose heavy**.

**Métrica:** F1 macro (promedio del F1 de cada clase; 1 = perfecto). Se usa en lugar de la exactitud porque hay
2-3 veces más muestras "mal hecho" que "bien hecho": un modelo que siempre dice "mal hecho" tendría ~70 % de
exactitud pero F1 macro ~0.43.

**Validación:** cruzada de 5 folds separando por video (las ventanas de un mismo video nunca están a la vez en
entrenamiento y prueba).

**Datos:** QEVD-FIT-300K, ventanas de 2 s (30 cuadros).

| Ejercicio | Videos | Muestras (ventanas) |
|---|---|---|
| Lagartija | 548 | 1,912 |
| Sentadilla | 795 | 2,786 |
| Plancha | 583 | 1,914 |

(Conteo con el modelo *full*; con *heavy* se actualiza al volver a extraer — `extract_features.py` lo imprime.)

## Bien hecho / mal hecho

> Pendiente: correr `notebooks/entrenar_colab.ipynb` con MediaPipe heavy y copiar aquí
> `results/resultados_label.csv`.

| MLP | Lagartija | Sentadilla | Plancha |
|---|---|---|---|
| Vectores de MediaPipe (ángulos + coordenadas 3D) | | | |
| Solo ángulos (experimento) | | | |

## Qué error es

| MLP | Lagartija (4 clases) | Sentadilla (4 clases) | Plancha (3 clases) |
|---|---|---|---|
| Vectores de MediaPipe | | | |

Al azar sería 0.25 / 0.25 / 0.33.

## Qué hace que la MLP funcione

- **Pesos por clase.** Sin compensar el desbalance, una MLP casi nunca predice "bien hecho" (en pruebas solo lo
  decía en el 6-9 % de las muestras, cuando en realidad son el 26-33 %).
- **Coordenadas además de ángulos.** Con solo los ángulos la red tiene muy poca información; las coordenadas 3D le
  dan la postura completa.
- **Normalización por tamaño del cuerpo, aumento de datos (espejo, giro), L2, dropout y early stopping** para que
  no memorice personas.

## Limitaciones

1. **QEVD está grabado de frente**: en plancha y lagartija la cabeza y el torso tapan cadera, rodillas y tobillos,
   así que MediaPipe estima esos puntos en lugar de verlos. Por eso se usa el modelo heavy, el más preciso.
2. **Los clips no dicen quién es la persona.** La validación separa por video, no por persona: si alguien aparece en
   varios clips, las métricas pueden salir optimistas. La prueba honesta es con el equipo frente a la cámara.
3. **"Espalda curva" no se mide directamente**: MediaPipe no da puntos de la columna, solo hombro y cadera.
4. Las ventanas heredan la etiqueta de todo el video: en un video "mal hecho" puede haber ventanas que se ven bien.
