# Datasets para el proyecto

Buscamos videos de **lagartija, sentadilla y plancha** etiquetados como **correcta / incorrecta**.
Ningún dataset público cubre los tres ejercicios con nuestras etiquetas, así que la estrategia es:
**juntar varios datasets públicos + grabar los nuestros**.

Revisado: 30 nov 2026.

## Prioridad A: usar ya

| Dataset | Ejercicios que nos sirven | Etiquetas | Acceso | Notas |
|---|---|---|---|---|
| **Multi-View Raw Video Dataset of Seven Fitness Exercises** (Mendeley, 2026) <br> https://data.mendeley.com/datasets/kgbb3yn47p/2 | lagartija (*standard push-up*), sentadilla (*bodyweight squat*) | buena / mala forma | **Descarga directa, CC BY 4.0** | 26 personas, vistas frontal, **lateral** y diagonal. Solo usar la vista lateral (nuestros ángulos son 2D de perfil). El nombre del archivo trae sujeto, ejercicio, calidad y vista, así que se puede convertir a `data/raw/` con un script. **Es el mejor punto de partida.** |
| **EC3D** (EPFL, ACCV 2022) <br> https://github.com/Jacoo-Zhao/3D-Pose-Based-Feedback-For-Physical-Exercises | sentadilla, **plancha** (+ desplante) | sentadilla: correcta, pies muy abiertos, rodillas hacia adentro. Plancha: correcta, espalda arqueada, espalda encorvada | Repo de GitHub | Pocas personas (4), pero es de los pocos con **plancha incorrecta**. Revisar si trae video o solo poses 2D/3D; si son poses, hace falta un conversor aparte (no pasa por MediaPipe). Los errores de sentadilla son de vista frontal, así que con nuestros ángulos de perfil casi no se ven. |

## Prioridad B: pedir acceso ya (tarda días)

| Dataset | Qué tiene | Acceso |
|---|---|---|
| **QEVD-FIT-300K** (Qualcomm) <br> https://www.qualcomm.com/developer/software/qevd-dataset | ~289k clips cortos de 148 ejercicios con variaciones, incluyendo errores comunes. Es el que ya habíamos propuesto. | Registro en Qualcomm + acuerdo de investigación. Revisar la lista de clases (PDF en la página) para ver qué variaciones de push-up / squat / plank trae. |
| **Fitness-AQA** (ECCV 2022) <br> https://github.com/ParitoshParmar/Fitness-AQA | BackSquat con errores etiquetados por expertos (rodillas hacia adentro, rodillas adelante, **sentadilla poco profunda**). Videos "in the wild". | Formulario de Google (en el README del repo), uso no comercial. Es sentadilla con barra, pero "poco profunda" coincide con `incorrecta_poca_profundidad`. |
| **IMCD** (Isometric-Multiclass Dataset, 2025) <br> https://arxiv.org/abs/2506.11774 | **Plancha correcta, cadera muy alta y cadera muy baja**: justo nuestras clases. +3,600 clips, 6 poses, ~10 personas. | Los autores dijeron que lo publicarían tras la aceptación del artículo. **Escribirles por correo** (vienen en el PDF). |
| **FLEX** (2025) <br> https://github.com/HaoYin116/FLEX | 20 ejercicios con peso, 38 personas, errores anotados por expertos, multivista. | Procedimiento de acceso en el repo. Útil sobre todo si incluye sentadilla. |
| **EJUST-SQUAT-21** <br> https://www.scitepress.org/Papers/2022/113479/113479.pdf | Sentadilla multiclase y multi-etiqueta con errores naturales (gente sin instrucción). | Ver el artículo; probablemente hay que pedirlo a los autores. |

## Prioridad C: apoyo / solo como extra

- **Penn Action**: tiene sentadillas y lagartijas, pero **solo bien hechas**. Sirve para tener más ejemplos de la clase `correcta` de más personas.
- **Kaggle "Workout/Exercises Video Dataset"**: solo dice *qué* ejercicio es, no si está bien hecho. Se puede usar igual que Penn Action, revisando a mano.
- **Squat Dataset** (Binus, Zenodo 2025): https://zenodo.org/records/17558630. Son **imágenes** (no video) de sentadilla correcta/incorrecta, descarga abierta (~824 MB). Sirve para un clasificador por cuadro o para calibrar umbrales de `exercises.py`.
- **Non-standard Squat Posture (Zenodo 2026)**: https://zenodo.org/records/18859797. Solo esqueletos, sin video.
- **Yoga Poses Dataset (Kaggle)**: tiene imágenes de plancha **correcta**.

## Plan de datos por ejercicio

| Ejercicio | De dónde salen los datos |
|---|---|
| Lagartija | Mendeley (vista lateral). Opcional: videos propios como prueba con gente nueva. |
| Sentadilla | Mendeley (vista lateral). Opcional: videos propios como prueba; Fitness-AQA si llega el acceso. |
| Plancha | **Grabación propia** (obligatoria). Se reemplaza o complementa con IMCD / QEVD si llegan a tiempo. |

Mendeley solo etiqueta buena/mala forma, así que lagartija y sentadilla quedan como `incorrecta/` sin tipo de error.

## Datos propios: solo plancha

No hay un dataset público descargable con plancha mal hecha, así que **cada integrante se graba** (5 personas = 5 sujetos;
`train.py` necesita al menos 3 personas distintas para validar separando por persona).

Por persona:
- ~5 planchas correctas → `data/raw/plancha/correcta/`
- ~3 con cadera caída → `data/raw/plancha/incorrecta_cadera_caida/`
- ~3 con cadera alta → `data/raw/plancha/incorrecta_cadera_alta/`

De 10-20 s cada una (unos 10 minutos por persona). Nombre: `<persona>_<n>.mp4`, p. ej. `ana_001.mp4`.

### Cómo grabar: un solo ángulo, de perfil

- **Cámara de lado (perfil), no 360° ni varias vistas.** `features.py` calcula los ángulos en 2D; de frente o
  en diagonal la perspectiva los deforma y el modelo se confunde.
- Cámara a la altura de la cadera, a ~2-3 m, lo más perpendicular posible al cuerpo.
- Cuerpo completo visible (cabeza a tobillos), buena luz, una sola persona en cuadro.
- Lado izquierdo o derecho da igual (`pick_side` elige el más visible). Variar lado, altura de cámara, fondo y
  ropa ayuda; grabar de frente no.
- Del dataset de Mendeley usar **solo la vista lateral** y descartar la frontal y la diagonal.

## Ojo con las licencias

Casi todos son **solo investigación / no comercial**. Para la escuela está bien, pero:
- No subir los videos al repo (el `.gitignore` ya lo evita).
- Citar cada dataset en el reporte.
