# Datasets para el proyecto

Buscamos videos de **lagartija, sentadilla y plancha** etiquetados como **correcta / incorrecta**.
Ningún dataset público cubre los tres ejercicios con nuestras etiquetas, así que la estrategia es:
**QEVD como fuente principal + videos propios como prueba**.

Revisado: 2 dic 2026.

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
  a la cámara. Por eso el proyecto usa coordenadas **3D** de MediaPipe en lugar de ángulos 2D de perfil.
- **No dicen quién es la persona.** Cada archivo trae un prefijo distinto (`qevd9b4a8f_001.mp4`), así que
  `train.py` trata cada clip como una persona diferente. Si alguien sale en varios clips, la validación sale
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

## Otros datasets (por si hacen falta más datos)

| Dataset | Qué tiene | Acceso / nota |
|---|---|---|
| **Multi-View Raw Video Dataset of Seven Fitness Exercises** (Mendeley, 2026) <br> https://data.mendeley.com/datasets/kgbb3yn47p/2 | Push-up y sentadilla con buena / mala forma, 26 personas, vistas frontal, lateral y diagonal | Descarga directa, CC BY 4.0. Con los features 3D se pueden usar todas las vistas; trae el sujeto en el nombre, útil para validar por persona. Solo dice buena/mala, sin tipo de error. |
| **EC3D** (EPFL) <br> https://github.com/Jacoo-Zhao/3D-Pose-Based-Feedback-For-Physical-Exercises | Sentadilla (rodillas hacia adentro, pies muy abiertos) y plancha (espalda arqueada / encorvada), 4 personas | Revisar si trae video o solo poses. |
| **Fitness-AQA** <br> https://github.com/ParitoshParmar/Fitness-AQA | Sentadilla con barra: rodillas hacia adentro, rodillas adelante, poco profunda | Formulario de Google, uso no comercial. |
| **IMCD** <br> https://arxiv.org/abs/2506.11774 | Plancha con cadera muy alta / muy baja | No publicado aún; pedir a los autores. |
| **FLEX** <br> https://github.com/HaoYin116/FLEX | 20 ejercicios con peso, errores anotados, multivista | Procedimiento de acceso en el repo. |
| **EJUST-SQUAT-21** | Sentadilla multi-etiqueta con errores naturales | Pedir a los autores. |
| Penn Action, Kaggle Workout Video Dataset | Solo ejercicios bien hechos / solo qué ejercicio es | Extra para la clase `correcta`. |

## Ojo con las licencias

Casi todos son **solo investigación / no comercial**. Para la escuela está bien, pero:
- No subir los videos al repo (el `.gitignore` ya lo evita).
- Citar cada dataset en el reporte.
