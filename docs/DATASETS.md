# Datos de la práctica

**Fuente principal: dataset propio grabado con la cámara** (`src/grabar.py`), con la cámara **fija y de lado**,
el mismo acomodo que la demo en vivo. Instrucciones y plan de grabación en [`data/README.md`](../data/README.md).

**Mínimo 500 muestras por ejercicio:** una muestra es una ventana de 2 s (30 cuadros) con el vector de MediaPipe de
la persona en cada cuadro. Una toma de 20 s da ~19 muestras; con el plan de grabación salen ~570-660 por ejercicio.
`python src/grabar.py --conteo` da la estimación y `extract_features.py` el conteo real.

Ventaja de grabar el dataset propio: cada video dice quién es la persona (`<persona>_<n>.mp4`), así que la
validación separa **por persona** de verdad (la MLP se prueba con alguien que no vio al entrenar).

## Opcional: QEVD-FIT-300K (Qualcomm)

El equipo tiene también 1,943 clips de QEVD clasificados en el Drive (carpetas `Lagartijas/`, `Sentadillas/`,
`Plancha/`). Se pueden agregar al entrenamiento (`USAR_QEVD = True` en el notebook), pero:

- **Están grabados de frente**, no de lado como la demo: la cadera y las piernas quedan tapadas y MediaPipe las
  estima. La MLP pone el esqueleto en una orientación fija, lo que ayuda, pero MediaPipe se equivoca distinto de
  frente que de lado.
- **No dicen quién es la persona** (cada clip trae un prefijo distinto).
- Licencia solo de investigación: no subir los videos ni los modelos al repo y citar QEVD en el reporte.

Recomendación: entrenar primero solo con el dataset propio, y probar si agregar QEVD mejora la validación
por persona. Quedarse con lo que salga mejor.
