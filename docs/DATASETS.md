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

## Opcional: Mendeley, "Multi-View Raw Video Dataset of Seven Fitness Exercises" (lagartija y sentadilla)

DOI [10.17632/kgbb3yn47p.3](https://data.mendeley.com/datasets/kgbb3yn47p/3), licencia CC BY 4.0. 26 personas
grabadas con celular en un gimnasio, **de frente, de lado y en diagonal**; trae lagartija estándar y sentadilla sin
peso (y otros 5 ejercicios que no usamos), etiquetados como buena o mala forma. **No trae plancha** y no dice qué error.

Cómo usarlo:

1. En la página de Mendeley, botón **Download All** → subir el zip a `Ejercicios/Externos/Mendeley/` del Drive.
2. En el notebook, `USAR_MENDELEY = True`. La primera vez corre `src/filtrar_vista.py`, que con MediaPipe heavy mide
   desde qué ángulo ve la cámara a la persona y **solo guarda los videos de lado** en
   `Externos/Mendeley/lateral/<ejercicio>/<correcta | incorrecta>/ext<persona>_<n>.mp4`
   (reporte en `Externos/Mendeley/vista_mendeley.csv`).
3. Los mal hechos van a `incorrecta/` sin tipo: cuentan para el modelo bien / mal, no para el de tipo de error.

```bash
python src/filtrar_vista.py --src mendeley.zip         # solo ver cuántos hay de lado
python src/filtrar_vista.py --src mendeley.zip --dst data/raw --copiar
```

Cómo se mide el ángulo: de lado, los dos hombros y las dos caderas quedan casi encimados en la imagen; de frente
quedan separados. `separación = (ancho de hombros + ancho de caderas) / 2 / largo del torso` → ≈0 de lado, ≈0.55
de frente → se convierte a grados (90° = de lado). Se aceptan ≥ 60°, con la persona detectada en ≥ 60 % de los
cuadros y la cadera visible.

## Referencia (no para entrenar): EC3D, solo plancha

EC3D ([Zhao et al., ACCV 2022](https://arxiv.org/abs/2208.03257)) tiene sentadilla, zancada y plancha hechas bien y
mal por 4 personas; en plancha: correcta (33 repeticiones), espalda arqueada (30) y espalda encorvada (40).
**No publica videos**, solo esqueletos 3D ya calculados (25 articulaciones), así que no se le puede pasar MediaPipe
y **no cumple** "MediaPipe saca los vectores". La parte de plancha quedó en `Ejercicios/Externos/EC3D/` del Drive
solo como referencia para el reporte.
