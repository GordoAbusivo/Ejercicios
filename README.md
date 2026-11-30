# Detección de ejercicios correctos e incorrectos

Proyecto de Machine Learning que analiza un video (o la webcam) y dice si una
**lagartija**, **sentadilla** o **plancha** se está haciendo con buena forma.

**Cómo funciona**

1. **MediaPipe Pose** detecta 33 puntos del cuerpo en cada cuadro.
2. Con esos puntos se calculan ángulos (codo, rodilla, cadera, alineación del cuerpo).
3. Se agrupan en ventanas de 2 s y se resumen (mín, máx, media, desv. est., rango).
4. Un clasificador decide **correcta / incorrecta**.
5. Además hay reglas geométricas simples que dicen *qué* está mal (cadera caída, torso inclinado…).

```
Video → MediaPipe → ángulos por cuadro → ventanas de 2 s → clasificador → correcta / incorrecta
```

## Estructura

```
├── src/
│   ├── config.py            # parámetros (fps, tamaño de ventana)
│   ├── pose_utils.py        # MediaPipe Pose (API nueva PoseLandmarker)
│   ├── features.py          # ángulos y features por ejercicio
│   ├── exercises.py         # reglas geométricas (umbrales ajustables)
│   ├── extract_features.py  # videos → data/processed/features.csv
│   ├── train.py             # entrena y evalúa (RandomForest o red neuronal MLP)
│   └── predict_realtime.py  # demo con webcam o video
├── tests/test_features.py
├── data/                    # ver data/README.md para la estructura de videos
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

**1. Graba y organiza tus videos** (ver [`data/README.md`](data/README.md)):

```
data/raw/lagartija/correcta/ana_001.mp4
data/raw/lagartija/incorrecta_cadera_caida/ana_002.mp4
```

**2. Extrae features:**

```bash
python src/extract_features.py
```

**3. Entrena (uno por ejercicio):**

```bash
python src/train.py --exercise lagartija --model rf
python src/train.py --exercise sentadilla --model mlp
python src/train.py --exercise plancha
```

**4. Prueba en vivo:**

```bash
python src/predict_realtime.py --exercise lagartija --source 0 --model models/lagartija_rf.joblib
python src/predict_realtime.py --exercise plancha --source video.mp4
```

Sin `--model` solo muestra las reglas geométricas.

**5. Tests:** `pytest`

## Qué detecta

| Ejercicio | Features principales | Errores típicos |
|---|---|---|
| Lagartija | ángulo de codo, alineación hombro-cadera-tobillo, desviación de cadera | cadera caída, cadera alta, no bajar lo suficiente |
| Sentadilla | ángulo de rodilla y cadera, inclinación del torso, rodilla adelantada | poca profundidad, torso muy inclinado |
| Plancha | alineación del cuerpo, desviación de cadera, ángulo de codo | cadera caída, cadera alta |

Los umbrales de `src/exercises.py` son valores iniciales de referencia: **ajústalos con tus propios videos**.

## Dataset

Ningún dataset público trae los tres ejercicios con nuestras etiquetas, así que se combinan:

- **Lagartija y sentadilla:** dataset de Mendeley (26 personas, buena/mala forma, solo la vista **lateral**).
- **Plancha:** **grabación propia**, porque no hay un dataset público descargable con plancha mal hecha.
  Cada integrante graba ~5 correctas, ~3 con cadera caída y ~3 con cadera alta.
- Opcional: algunos videos propios de lagartija y sentadilla para probar el modelo con gente que no vio al entrenar.

**Todo se graba desde un solo ángulo, de perfil** (no 360°): los ángulos se calculan en 2D y solo son correctos con la cámara de lado.
Se puede variar lado izquierdo/derecho, altura de la cámara, fondo y ropa, pero no grabar de frente.

Lista completa de datasets, links y cómo pedir acceso en [`docs/DATASETS.md`](docs/DATASETS.md):
Mendeley Seven Fitness Exercises (push-up y squat con buena/mala forma, CC BY 4.0), EC3D (sentadilla y plancha con errores),
QEVD-FIT-300K (Qualcomm), Fitness-AQA, IMCD (plancha con cadera alta/baja), FLEX, EJUST-SQUAT-21.

Reparto de trabajo del equipo: [`docs/TAREAS.md`](docs/TAREAS.md).

## Decisiones de diseño

- **Validación por persona.** `train.py` separa por persona (prefijo del nombre del archivo). Si un mismo sujeto cae en train y test, la precisión sale inflada.
- **Baseline antes que Transformer.** Con pocos videos, RandomForest/MLP sobre ángulos suele rendir igual o mejor que una red secuencial. Si el profesor pide redes profundas, el siguiente paso natural es una **LSTM/GRU o Transformer sobre la secuencia de ángulos** (misma extracción, otra cabeza), y compararla contra este baseline en el reporte.
- **Vista lateral.** Los ángulos se calculan en 2D, por eso la cámara debe estar de perfil.

## Limitaciones y trabajo futuro

- Solo una persona en cuadro y cuerpo completo visible.
- Sin conteo de repeticiones ni segmentación por repetición (se usan ventanas fijas).
- Modelo secuencial (LSTM / Transformer) sobre los ángulos por cuadro.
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
