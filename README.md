# Detección de ejercicios bien y mal hechos con MediaPipe + MLP

Clasifica en video (o en vivo con la cámara) si **lagartijas, sentadillas y planchas** están **bien hechas o mal
hechas**. MediaPipe saca los vectores de la persona y una **red neuronal MLP** decide.

## Requisitos de la práctica

| Requisito | Cómo se cumple |
|---|---|
| Tres ejercicios | lagartija, sentadilla y plancha |
| Representación bien hecho / mal hecho | carpetas `correcta/` e `incorrecta_<error>/` → etiqueta bien / mal hecho |
| MediaPipe para sacar los vectores de la persona | MediaPipe Pose **heavy** → vector por cuadro (`src/features.py`) |
| Mínimo 500 muestras por ejercicio | 548 / 795 / 583 videos de QEVD → 1,912 / 2,786 / 1,914 ventanas de 2 s |
| Cámara lista | `src/predict_realtime.py` (webcam) y `src/colab_webcam.py` (webcam dentro de Colab) |
| Solo MLP | `src/train_mlp.py`: perceptrón multicapa (capas densas) en Keras |

## Cómo funciona

```
video / cámara → MediaPipe Pose heavy → vector de la persona en cada cuadro → ventana de 30 cuadros (2 s) → MLP → bien / mal hecho
```

1. **MediaPipe Pose (modelo heavy)** detecta 33 puntos del cuerpo con coordenadas 3D en metros.
2. **Vector de la persona** por cuadro (`src/features.py`):
   - unos pocos ángulos del ejercicio (codo, alineación hombro-cadera-tobillo, desviación de la cadera, rodilla…), y
   - las coordenadas 3D de 12 articulaciones (hombros, codos, muñecas, caderas, rodillas, tobillos).
3. Se juntan **30 cuadros** (2 s a 15 fps) en una muestra.
4. La **MLP** (`src/train_mlp.py`):
   `normalización por tamaño del cuerpo → Flatten → Dense(256) → Dropout → Dense(128) → Dropout → Dense(64) → Softmax`,
   con regularización L2, pesos por clase (hay más muestras "mal hecho"), aumento de datos (espejo izquierda↔derecha
   y giro ±15°) y early stopping.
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
│   ├── features.py          # vector de la persona: ángulos + coordenadas 3D
│   ├── extract_features.py  # videos → data/processed/secuencias.npz
│   ├── mlp_layers.py        # normalización por tamaño del cuerpo y aumento de datos
│   ├── train_mlp.py         # entrena y evalúa la MLP
│   ├── predict_realtime.py  # demo con la cámara o con un video
│   └── colab_webcam.py      # demo con la cámara dentro de Google Colab
├── notebooks/entrenar_colab.ipynb   # todo el proceso en Google Colab con los videos del Drive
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

**1. Videos** en `data/raw/` (ver [`data/README.md`](data/README.md)); la carpeta del Drive con QEVD se copia tal cual:

```
data/raw/Plancha/correcta/qevd9b4a8f_001.mp4
data/raw/Plancha/incorrecta_cadera_caida/miguel_001.mp4
```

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

**4. Cámara:**

```bash
python src/predict_realtime.py --exercise plancha                  # webcam
python src/predict_realtime.py --exercise lagartija --save demo.mp4
python src/predict_realtime.py --exercise sentadilla --source video.mp4
```

**Todo en Google Colab:** [`notebooks/entrenar_colab.ipynb`](notebooks/entrenar_colab.ipynb) lee los videos del Drive,
saca los vectores, entrena la MLP y abre la cámara en el navegador.

## Datos

Videos de **QEVD-FIT-300K** (Qualcomm) ya clasificados en el Drive del equipo, más videos propios del equipo como
prueba. Ver [`docs/DATASETS.md`](docs/DATASETS.md). Los videos y modelos **no** se suben a GitHub (licencia de
investigación de QEVD); el `.gitignore` lo evita.

Resultados: [`docs/RESULTADOS.md`](docs/RESULTADOS.md) · Tareas del equipo: [`docs/TAREAS.md`](docs/TAREAS.md).

## Decisiones de diseño

- **Coordenadas 3D de MediaPipe.** QEVD está grabado de frente; en 2D la perspectiva deforma los ángulos.
  Con las coordenadas *world* de MediaPipe (metros, origen en la cadera) casi no dependen de la cámara.
- **Normalización por tamaño del cuerpo** dentro de la MLP: coordenadas centradas en la cadera y divididas entre el
  largo del torso, para que la red se fije en la postura y no en la estatura.
- **Pesos por clase.** Hay 2-3 veces más muestras "mal hecho"; sin compensarlo la MLP casi nunca dice "bien hecho".
- **Validación separando por video**: las ventanas de un mismo video nunca están a la vez en entrenamiento y prueba.

## Limitaciones

- QEVD está grabado de frente: en plancha y lagartija la cadera y las piernas quedan tapadas y MediaPipe las estima.
  Por eso se usa el modelo heavy, el más preciso.
- Los clips de QEVD no dicen quién es la persona: la prueba honesta es con el equipo frente a la cámara.
- "Espalda curva" no se mide directamente (MediaPipe no da puntos de la columna).
