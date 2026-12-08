"""Parámetros compartidos entre extracción, entrenamiento y tiempo real.
Deben ser los mismos en los tres pasos, si no el modelo ve datos distintos a los de entrenamiento."""

import os

# Qué puntos de MediaPipe usa la MLP:
#   "2d" -> los puntos de la IMAGEN (cámara de lado): lo que se ve en el video. Es el que se usa.
#   "3d" -> los puntos "world" que MediaPipe estima en metros (la profundidad z la adivina).
COORDS = os.environ.get("EJ_COORDS", "2d")

POSE_MODEL = "heavy"   # modelo de MediaPipe Pose: "lite" | "full" | "heavy" (el más preciso)
TARGET_FPS = 15        # los videos se submuestrean a ~15 cuadros por segundo
WINDOW_FRAMES = 30     # ventana de 2 s (30 cuadros a 15 fps)
STRIDE_FRAMES = 15     # desplazamiento entre ventanas al entrenar
MIN_VISIBILITY = 0.5   # visibilidad media mínima de los puntos que usa el ejercicio (el mejor lado de cada uno)
MIN_FRAMES = 10        # mínimo de cuadros válidos para aceptar una ventana
MIN_MUESTRAS = 500     # mínimo de muestras (ventanas de 2 s) por ejercicio que pide la práctica

# Clases que se graban por ejercicio (nombre de la carpeta dentro de data/raw/<ejercicio>/)
CLASES = {
    "lagartija": ["correcta", "incorrecta_cadera_caida", "incorrecta_cadera_alta", "incorrecta_no_baja"],
    "sentadilla": ["correcta", "incorrecta_poca_profundidad", "incorrecta_espalda_curva",
                   "incorrecta_rodillas_adelante"],
    "plancha": ["correcta", "incorrecta_cadera_caida", "incorrecta_cadera_alta"],
}
