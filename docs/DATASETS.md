# Datos de la práctica

Videos de **lagartija, sentadilla y plancha** etiquetados como **bien hecho (correcta) / mal hecho (incorrecta)**.
Fuente principal: **QEVD-FIT-300K** (Qualcomm). Los videos del equipo sirven como prueba con personas nuevas.

**Mínimo 500 muestras por ejercicio:** se cumple con los videos de QEVD (548 / 795 / 583 videos con ventanas
válidas; 1,912 / 2,786 / 1,914 muestras de 2 s). `extract_features.py` imprime el conteo al terminar.

## Lo que ya tenemos: QEVD-FIT-300K (Qualcomm)

El equipo descargó QEVD (~120 GB) y separó **1,943 clips** de los tres ejercicios en el Drive del equipo,
ya en la estructura de `data/raw/` (~570 MB en total, clips de ~5 s a 30 fps):

| Ejercicio | correcta | errores |
|---|---|---|
| Lagartija | 146 | cadera alta 136 · cadera caída 66 · no baja 200 |
| Sentadilla | 200 | poca profundidad 200 · rodillas adelante 200 · espalda curva 195 |
| Plancha (sobre antebrazos, *elbow plank*) | 200 | cadera alta 200 · cadera caída 200 |

Cosas a tener en cuenta:

- **Están grabados de frente.** QEVD se grabó desde la perspectiva de un "entrenador virtual": la persona mira
  a la cámara. Por eso el proyecto usa coordenadas **3D** de MediaPipe (modelo heavy) en lugar de ángulos 2D.
- **No dicen quién es la persona.** Cada archivo trae un prefijo distinto (`qevd9b4a8f_001.mp4`), así que
  `train_mlp.py` trata cada clip como una persona diferente. Si alguien sale en varios clips, la validación sale
  optimista. Si el `fine_grained_labels.json` de QEVD trae un campo de participante o sesión, conviene usarlo
  para renombrar los archivos con ese prefijo.
- **"Espalda curva" no se mide bien**: MediaPipe no da puntos de la columna, solo hombro y cadera.
- Licencia de investigación de Qualcomm: no subir los videos a GitHub y citar el dataset en el reporte.

## Datos propios: prueba con gente nueva

Los videos propios ya no son la fuente principal: sirven como **conjunto de prueba honesto** (personas que el
modelo nunca vio) y para la demo. Cada integrante graba, **de frente** como QEVD:

- Plancha sobre antebrazos: ~3 correctas, ~2 con cadera caída, ~2 con cadera alta.
- Opcional: unas cuantas lagartijas y sentadillas (correctas y con algún error).

Instrucciones completas de grabación en [`data/README.md`](../data/README.md).

## Ojo con las licencias

QEVD es **solo para investigación / no comercial**. Para la escuela está bien, pero:
- No subir los videos ni los modelos al repo (el `.gitignore` ya lo evita).
- Citar QEVD en el reporte.
