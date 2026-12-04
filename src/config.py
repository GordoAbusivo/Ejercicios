"""Parámetros compartidos entre extracción, entrenamiento y tiempo real.
Deben ser los mismos en los tres pasos, si no el modelo ve datos distintos a los de entrenamiento."""

POSE_MODEL = "heavy"   # modelo de MediaPipe Pose: "lite" | "full" | "heavy" (el más preciso)
TARGET_FPS = 15        # los videos se submuestrean a ~15 cuadros por segundo
WINDOW_FRAMES = 30     # ventana de 2 s (30 cuadros a 15 fps)
STRIDE_FRAMES = 15     # desplazamiento entre ventanas al entrenar
MIN_VISIBILITY = 0.5   # visibilidad media mínima de los puntos que usa el ejercicio (el mejor lado de cada uno)
MIN_FRAMES = 10        # mínimo de cuadros válidos para aceptar una ventana
