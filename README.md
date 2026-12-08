# Detección de ejercicios bien y mal hechos con MediaPipe + MLP

Clasifica en video (o en vivo con la cámara) si **lagartijas, sentadillas y planchas** están **bien hechas o mal
hechas**. MediaPipe saca los vectores de la persona y una **red neuronal MLP** decide.

## Requisitos de la práctica

| Requisito | Cómo se cumple |
|---|---|
| Tres ejercicios | lagartija, sentadilla y plancha |
| Representación bien hecho / mal hecho | carpetas `correcta/` e `incorrecta_<error>/` → etiqueta bien / mal hecho |
| MediaPipe para sacar los vectores de la persona | MediaPipe Pose **heavy** → vector por cuadro (`src/features.py`) |
| Mínimo 500 muestras por ejercicio | dataset propio grabado con `src/grabar.py`, que lleva la cuenta (~570-660 por ejercicio con el plan de grabación) |
| Cámara lista | `src/grabar.py` (grabar el dataset), `src/predict_realtime.py` (demo) y `src/colab_webcam.py` (demo en Colab) |
| Solo MLP | `src/train_mlp.py`: perceptrón multicapa (capas densas) en Keras |

## Cómo funciona

```
cámara fija de lado → MediaPipe Pose heavy → vector de la persona en cada cuadro → ventana de 30 cuadros (2 s) → MLP → bien / mal hecho
```

1. **MediaPipe Pose (modelo heavy)** detecta 33 puntos del cuerpo en la imagen (2D, cámara de lado).
2. **Vector de la persona** por cuadro (`src/features.py`):
   - unos pocos ángulos del ejercicio (codo, alineación hombro-cadera-tobillo, desviación de la cadera, rodilla…), y
   - la posición (x, y) de 12 articulaciones (hombros, codos, muñecas, caderas, rodillas, tobillos), y
   - la visibilidad de cada una (MediaPipe la da baja cuando un punto está tapado y lo adivina).
3. Se juntan **30 cuadros** (2 s a 15 fps) en una muestra.
4. La **MLP** (`src/train_mlp.py`):
   `normalización del esqueleto → Flatten → Dense(256) → Dropout → Dense(128) → Dropout → Dense(64) → Softmax`.
   Los puntos se centran en la cadera, se escalan por el largo del torso y se voltean para que la persona mire
   siempre a la derecha, así no depende de la distancia a la cámara, la estatura ni hacia qué lado te grabaste. Lleva regularización L2, pesos por clase,
   aumento de datos (espejo izquierda↔derecha y ruido) y early stopping.
5. Una segunda MLP (opcional) dice **qué error** es (p. ej. cadera caída, poca profundidad).

| Ejercicio | Errores (carpetas `incorrecta_*`) |
|---|---|
| Lagartija | cadera alta, cadera caída, no baja |
| Sentadilla | poca profundidad, rodillas adelante, espalda curva |
| Plancha (sobre antebrazos) | cadera alta, cadera caída |

## Estructura

```
├── src/
│   ├── config.py            # parámetros compartidos (modelo de pose heavy, fps, tamaño de ventana)
│   ├── pose_utils.py        # MediaPipe Pose (API Tasks), modelo heavy por defecto
│   ├── grabar.py            # grabar el dataset propio con la cámara (y contar muestras)
│   ├── revisar_deteccion.py # ¿MediaPipe vio bien el cuerpo? tabla por video + hojas con el esqueleto
│   ├── filtrar_vista.py     # quedarse solo con los videos de lado de un dataset externo (Mendeley)
│   ├── features.py          # vector de la persona: ángulos + posición 2D de 12 articulaciones
│   ├── extract_features.py  # videos → data/processed/secuencias.npz
│   ├── mlp_layers.py        # normalización del esqueleto (posición, orientación, tamaño) y aumento de datos
│   ├── train_mlp.py         # entrena y evalúa la MLP
│   ├── interfaz.py          # panel de la demo: repeticiones, tiempo de plancha, consejos
│   ├── predict_realtime.py  # demo con la cámara o con un video
│   └── colab_webcam.py      # demo con la cámara dentro de Google Colab
├── notebooks/entrenar_colab.ipynb   # todo el proceso en Google Colab con los videos del Drive
├── notebooks/camara_colab.ipynb     # solo la cámara en tiempo real con los modelos guardados en el Drive
├── tests/                   # pytest (MediaPipe simulado)
├── docs/                    # DATASETS.md, TAREAS.md, RESULTADOS.md
├── data/                    # videos (NO se suben; ver data/README.md)
└── models/                  # modelos de MediaPipe y MLP entrenadas (NO se suben)
```

## Instalación

```bash
pip install -r requirements.txt
python -m pytest -q
```

La primera vez se descarga el modelo `pose_landmarker_heavy.task` de MediaPipe a `models/`.

## Uso

**1. Grabar el dataset** con la cámara fija y de lado (plan e instrucciones en [`data/README.md`](data/README.md)):

```bash
python src/grabar.py --exercise plancha --clase correcta --persona miguel
python src/grabar.py --exercise plancha --clase incorrecta_cadera_caida --persona miguel
python src/grabar.py --conteo          # cuántas muestras van por ejercicio y clase
```

Cada toma queda en `data/raw/<ejercicio>/<clase>/<persona>_<n>.mp4`. Súbanlas al Drive del equipo.

**2. Sacar los vectores con MediaPipe heavy:**

```bash
python src/extract_features.py --workers 4 --checkpoint data/processed/checkpoint
```

Al final muestra cuántas muestras hay por ejercicio y clase. Con `--checkpoint`, si se corta, continúa donde se quedó.

**3. Entrenar la MLP:**

```bash
python src/train_mlp.py                       # bien / mal hecho → models/<ejercicio>_mlp.keras
python src/train_mlp.py --target tipo_error   # qué error es   → models/<ejercicio>_mlp_errores.keras
python src/train_mlp.py --entrada angulos     # experimento: la MLP solo con ángulos
```

Validación cruzada de 5 folds separando por video; métrica F1 macro. Resultados en `results/resultados_<target>.csv`
y un reporte con la matriz de confusión por ejercicio.

**4. Cámara** (con el mismo acomodo que al grabar):

```bash
python src/predict_realtime.py                                   # cámara 0, empieza en lagartija
python src/predict_realtime.py --exercise plancha --camara 1      # otra cámara
python src/predict_realtime.py --save demo.mp4                    # además graba la demo
python src/predict_realtime.py --exercise sentadilla --source video.mp4
```

Teclas: `1` lagartija · `2` sentadilla · `3` plancha · `c` cambiar de cámara · `m` espejo · `r` reiniciar el
contador · `q` salir. El panel muestra bien/mal hecho (con barra de probabilidad), el consejo para corregir
("Sube la cadera", "Baja más"…) y las repeticiones buenas/totales; en plancha, el tiempo bien hecho. Las
repeticiones se cuentan con el ángulo del codo o de la rodilla, y cada una cuenta como bien hecha si la MLP la
calificó así mientras duró.

**Todo en Google Colab:** [`notebooks/entrenar_colab.ipynb`](notebooks/entrenar_colab.ipynb) lee los videos del Drive,
saca los vectores, entrena la MLP, guarda los modelos en el Drive y abre la cámara en el navegador.
**Solo la cámara** (sin volver a entrenar): [`notebooks/camara_colab.ipynb`](notebooks/camara_colab.ipynb).

## Datos

**Dataset propio** grabado por el equipo con la cámara fija de lado (`src/grabar.py`). Opcionalmente se pueden
agregar los clips de **QEVD-FIT-300K** (Qualcomm), que están grabados de frente. Ver [`docs/DATASETS.md`](docs/DATASETS.md).
Los videos y modelos **no** se suben a GitHub; el `.gitignore` lo evita.

Resultados: [`docs/RESULTADOS.md`](docs/RESULTADOS.md) · Tareas del equipo: [`docs/TAREAS.md`](docs/TAREAS.md).

## Decisiones de diseño

- **Cámara fija de lado.** De perfil se ve lo que decide si el ejercicio está bien: la línea hombro-cadera-tobillo
  (lagartija y plancha), la profundidad y la espalda (sentadilla). Se graba y se prueba con el mismo acomodo.
- **Puntos 2D de la imagen** (vista de lado): es exactamente lo que se ve en el video. MediaPipe también estima
  puntos 3D ("world"), pero la profundidad la adivina; se puede comparar con `--coords 3d`.
- **Normalización del esqueleto**: centrado en la cadera, dividido entre el largo del torso y volteado para mirar
  a la derecha, para que la red se fije en la postura y no en la estatura, la distancia ni el lado de la toma.
- **Pesos por clase.** Hay 2-3 veces más muestras "mal hecho"; sin compensarlo la MLP casi nunca dice "bien hecho".
- **Validación separando por persona**: las muestras de una persona nunca están a la vez en entrenamiento y prueba.

## Limitaciones

- El dataset propio tiene pocas personas (el equipo): la MLP puede funcionar peor con alguien de complexión muy distinta.
- De lado, el brazo y la pierna del lado lejano quedan tapados; MediaPipe los estima (la visibilidad lo indica).
- "Espalda curva" no se mide directamente (MediaPipe no da puntos de la columna, solo hombros y caderas).
