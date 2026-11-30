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

## Datos propios (obligatorio)

Aunque consigamos los públicos, **cada integrante se graba** (somos 5 = 5 sujetos). `train.py` necesita
al menos 3 personas distintas para validar separando por persona; con menos, la precisión sale inflada.

Mínimo por persona y por ejercicio: ~5 videos correctos + ~3 por cada tipo de error, de perfil y con el cuerpo completo.
Ver `data/README.md` para la estructura de carpetas y los nombres.

## Ojo con las licencias

Casi todos son **solo investigación / no comercial**. Para la escuela está bien, pero:
- No subir los videos al repo (el `.gitignore` ya lo evita).
- Citar cada dataset en el reporte.
