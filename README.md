# Detección de ejercicios correctos e incorrectos

Proyecto de Machine Learning que analiza un video (o la webcam) y dice si una
**lagartija**, **sentadilla** o **plancha** se está haciendo con buena forma.

**Cómo funciona**

1. **MediaPipe Pose** detecta 33 puntos del cuerpo en cada cuadro, con coordenadas **3D** en metros.
2. Con esos puntos se calculan ángulos en 3D (codo, rodilla, cadera, alineación del cuerpo). Como son 3D,
   casi no dependen de dónde está la cámara: sirven **de frente** (QEVD, webcam) y de perfil.
3. Se agrupan en ventanas de 2 s y se resumen (mín, máx, media, desv. est., rango).
4. Una **MLP** (perceptrón multicapa en Keras, `src/train_mlp.py`) decide **correcta / incorrecta** a partir de los
   vectores de MediaPipe de la ventana. Es el modelo de la práctica; los modelos clásicos y la CNN 1D quedan solo
   como comparación para el reporte.
5. Además hay reglas geométricas simples que dicen *qué* está mal (cadera caída, torso inclinado…).

```
Video → MediaPipe (CNN BlazePose) → ángulos 3D por cuadro → ventanas de 2 s ─┬→ resumen → 6 modelos clásicos ─┐
                                                                            └→ secuencia → CNN 1D ───────────┴→ correcta / incorrecta
```

## Estructura

```
├── src/
│   ├── config.py            # parámetros (fps, tamaño de ventana)
│   ├── pose_utils.py        # MediaPipe Pose (API nueva PoseLandmarker)
│   ├── features.py          # ángulos y features por ejercicio
│   ├── exercises.py         # reglas geométricas (umbrales ajustables)
│   ├── extract_features.py  # videos → data/processed/features.csv
│   ├── train.py             # entrena y evalúa un modelo (RandomForest o MLP)
│   ├── compare_models.py    # compara 6 modelos y guarda el mejor por ejercicio
│   ├── train_mlp.py         # MLP (Keras) con los vectores de MediaPipe: el modelo de la práctica
│   ├── mlp_layers.py        # normalización por tamaño del cuerpo y aumento de datos de la MLP
│   ├── train_cnn.py         # CNN 1D (Keras) sobre la secuencia de cuadros (comparación)
│   ├── elegir_modelo.py     # elige el mejor modelo por ejercicio (--model auto)
│   ├── colab_webcam.py      # demo con la webcam dentro de Google Colab
│   └── predict_realtime.py  # demo con webcam o video
├── tests/                   # pytest: features 3D, pose_utils, extracción y pipeline (MediaPipe simulado)
├── docs/                    # DATASETS.md y TAREAS.md
├── data/                    # ver data/README.md para la estructura de videos
├── notebooks/entrenar_colab.ipynb   # todo el proceso en Google Colab con los videos del Drive
├── results/                 # tablas y reportes de compare_models.py
└── models/                  # modelos entrenados (.joblib)
```

## Instalación

```bash
git clone <URL-de-tu-repo>
cd deteccion-ejercicios
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> MediaPipe funciona mejor con Python 3.9–3.12.

> **Modelo de pose.** La primera vez que corras `extract_features.py` o `predict_realtime.py` se descarga
> solo el modelo de MediaPipe a `models/` (necesita internet). Si falla, el mensaje de error trae el link
> para bajarlo a mano y dejarlo en `models/`. Ese archivo (`*.task`) no se sube a GitHub.
>
> El proyecto usa la API nueva de MediaPipe (`PoseLandmarker`). La vieja (`mp.solutions`) ya no existe
> en versiones recientes.

## Uso

**1. Baja los videos y organízalos** (ver [`data/README.md`](data/README.md)). La carpeta del Drive con QEVD
se puede copiar tal cual a `data/raw/` (`Lagartijas/`, `Sentadillas/`, `Plancha/` se reconocen solas):

```
data/raw/Plancha/correcta/qevd9b4a8f_001.mp4
data/raw/Plancha/incorrecta_cadera_caida/miguel_001.mp4
```

**2. Extrae features** (los ~1,900 clips de QEVD tardan; usa varios procesos):

```bash
python src/extract_features.py --workers 4
python src/extract_features.py --exercise plancha --out data/processed/plancha.csv   # solo uno
```

**3. Compara modelos y elige el mejor** (por ejercicio):

```bash
python src/compare_models.py                       # correcta / incorrecta
python src/compare_models.py --target tipo_error   # qué error es
```

Prueba Regresión logística, K-NN, SVM, Random Forest, Gradient Boosting y MLP con validación cruzada por sujeto,
elige el de mejor **F1 macro** y lo guarda en `models/<ejercicio>_mejor.joblib` (y `_errores.joblib`).
Las tablas y reportes quedan en `results/`. (`train.py` sigue sirviendo para entrenar un solo modelo a mano.)

**3a. MLP (modelo de la práctica)** (necesita TensorFlow: `pip install -r requirements-cnn.txt`; en Colab ya viene):

```bash
python src/train_mlp.py                            # bien / mal hecho → models/<ejercicio>_mlp.keras
python src/train_mlp.py --target tipo_error        # qué error es   → models/<ejercicio>_mlp_errores.keras
python src/train_mlp.py --entrada angulos          # comparación: MLP solo con ángulos
python src/predict_realtime.py --exercise plancha --model models/plancha_mlp.keras --errores models/plancha_mlp_errores.keras
```

**3b. (Opcional, comparación) CNN 1D** (necesita TensorFlow: `pip install -r requirements-cnn.txt`; en Colab ya viene):

```bash
python src/train_cnn.py                            # correcta / incorrecta → models/<ejercicio>_cnn.keras
python src/train_cnn.py --target tipo_error        # qué error es → models/<ejercicio>_cnn_errores.keras
python src/train_cnn.py --entrada completa         # experimento: + coordenadas 3D de 12 articulaciones
```

Usa `data/processed/secuencias.npz` (lo genera `extract_features.py`) y agrega su fila a la misma tabla de
`results/comparacion_<target>.csv`, así queda comparada contra los modelos clásicos.

**Todo en Google Colab:** [`notebooks/entrenar_colab.ipynb`](notebooks/entrenar_colab.ipynb) lee los videos de tu
Drive, extrae features, compara los modelos, hace una gráfica y guarda los modelos en el Drive.
Ábrelo en https://colab.research.google.com → *GitHub* → `GordoAbusivo/Ejercicios` → `notebooks/entrenar_colab.ipynb`.
El repo es público, así que no hace falta token.

**4. Demo en vivo** (con los modelos en `models/`):

```bash
python src/predict_realtime.py --exercise plancha --model auto         # webcam, el de mejor F1 (results/)
python src/predict_realtime.py --exercise plancha                      # webcam, usa plancha_mejor.joblib
python src/predict_realtime.py --exercise sentadilla --errores models/sentadilla_errores.joblib
python src/predict_realtime.py --exercise lagartija --save demo.mp4    # además graba la demo
python src/predict_realtime.py --exercise plancha --source video.mp4
python src/predict_realtime.py --exercise plancha --model models/plancha_cnn.keras --errores models/plancha_cnn_errores.keras
```

Si no hay modelo, solo muestra las reglas geométricas. La predicción se suaviza con las últimas 5 ventanas.

**5. Tests:** `pytest`

## Qué detecta

| Ejercicio | Features principales | Errores típicos |
|---|---|---|
| Lagartija | ángulo de codo, alineación hombro-cadera-tobillo, desviación de cadera | cadera caída, cadera alta, no bajar lo suficiente |
| Sentadilla | ángulo de rodilla y cadera, profundidad, inclinación del torso, rodilla adelantada, apertura de rodillas | poca profundidad, rodillas adelante, rodillas hacia adentro, espalda curva* |
| Plancha | alineación del cuerpo, desviación de cadera, ángulo de codo | cadera caída, cadera alta |

Los umbrales de `src/exercises.py` son valores iniciales de referencia: **ajústalos con los videos reales**.

\* La curvatura de la espalda no se puede medir con MediaPipe (solo da hombro y cadera, no la columna); el modelo
la aprende a medias a través de la inclinación del torso y el ángulo de cadera.

## Dataset

Los datos principales son **1,943 clips de QEVD-FIT-300K** (Qualcomm), ya clasificados en el Drive del equipo:

| Ejercicio | correcta | errores |
|---|---|---|
| Lagartija | 146 | cadera alta 136 · cadera caída 66 · no baja 200 |
| Sentadilla | 200 | poca profundidad 200 · rodillas adelante 200 · espalda curva 195 |
| Plancha (sobre antebrazos) | 200 | cadera alta 200 · cadera caída 200 |

Los clips de QEVD están grabados **de frente** (la persona mira a la cámara), por eso los features son 3D.
Los videos propios se graban **igual: de frente**, y sirven sobre todo como prueba con gente que el modelo no vio.

Lista completa de datasets, links y cómo pedir acceso en [`docs/DATASETS.md`](docs/DATASETS.md):
EC3D (sentadilla y plancha con errores),
QEVD-FIT-300K (Qualcomm), Fitness-AQA, IMCD (plancha con cadera alta/baja), FLEX, EJUST-SQUAT-21.

Reparto de trabajo del equipo: [`docs/TAREAS.md`](docs/TAREAS.md).

**Resultados** (tablas, modelos elegidos y limitaciones): [`docs/RESULTADOS.md`](docs/RESULTADOS.md).

## Decisiones de diseño

- **Validación por persona.** `train.py` separa por persona (prefijo del nombre del archivo). Si un mismo sujeto cae en train y test, la precisión sale inflada. Los archivos de QEVD no dicen quién es la persona (cada clip tiene su propio prefijo), así que la validación con QEVD puede salir optimista: la prueba honesta son los videos propios.
- **CNN 1D sobre la secuencia.** MediaPipe ya es una CNN (BlazePose) que convierte cada imagen en puntos; encima se entrena una CNN 1D propia que recorre los 30 cuadros de la ventana y aprende patrones de movimiento. Se compara en la misma tabla contra los modelos clásicos. Por defecto recibe los ángulos por cuadro: con las coordenadas crudas tiende a aprenderse a las personas (estatura, complexión) en vez de la postura, y eso se puede mostrar como experimento con `--entrada completa`.
- **Coordenadas 3D.** Se usan las coordenadas *world* de MediaPipe (metros, origen en la cadera) en lugar de los píxeles. En 2D la perspectiva deforma los ángulos si la cámara no está de perfil; en 3D casi no cambian, y las pruebas lo verifican girando esqueletos sintéticos. Cada feature promedia el lado izquierdo y el derecho pesando por su visibilidad.

## Limitaciones y trabajo futuro

- Solo una persona en cuadro y cuerpo completo visible.
- Sin conteo de repeticiones ni segmentación por repetición (se usan ventanas fijas).
- Probar LSTM / Transformer sobre la secuencia y compararlos contra la CNN 1D.
- Clasificación multiclase del tipo de error (`tipo_error` ya queda en el CSV).

## Subir a GitHub

```bash
git init
git add .
git commit -m "Proyecto inicial: detección de forma en ejercicios"
git branch -M main
git remote add origin https://github.com/<tu-usuario>/deteccion-ejercicios.git
git push -u origin main
```

## Licencia

MIT. Los datasets de terceros tienen sus propias licencias (varios son solo investigación / no comercial).
