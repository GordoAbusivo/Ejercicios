# Reparto de tareas (5 integrantes)

Cada quien tiene un rol principal, y **los 5 se graban haciendo plancha**: es el único ejercicio sin
dataset público de forma incorrecta. Lagartija y sentadilla salen del dataset de Mendeley.

Que cada quien trabaje en su propia rama y abra Pull Request; el integrador revisa y hace merge.

| # | Rol | Responsable | Entregables |
|---|---|---|---|
| 1 | **Integración y demo** | QUECHO | Repo funcionando, revisar PRs, `predict_realtime.py` con webcam, ajuste de reglas en `exercises.py` |
| 2 | **Datos públicos** | _por asignar_ | Pedir accesos, descargar Mendeley, script de conversión a `data/raw/` |
| 3 | **Datos propios** | _por asignar_ | Instrucciones de grabación, consentimiento, juntar y revisar los videos de plancha |
| 4 | **Entrenamiento** | _por asignar_ | Correr `extract_features.py` + `train.py`, comparar modelos, tablas y gráficas |
| 5 | **Reporte** | _por asignar_ | Documento, marco teórico, metodología, presentación |

## Todos

- [ ] `git pull` → `pip install -r requirements.txt` → `pytest` (deben pasar 15).
- [ ] Grabarse haciendo **plancha**: ~5 correctas, ~3 con cadera caída y ~3 con cadera alta, de 10-20 s.
- [ ] **Un solo ángulo, de perfil** (no 360°): cámara a la altura de la cadera, a ~2-3 m, cuerpo completo, buena luz.
      Lado izquierdo o derecho da igual. Detalle en `docs/DATASETS.md`.
- [ ] Subir los videos al Drive del equipo (**no a GitHub**).
- [ ] Opcional: unas cuantas lagartijas y sentadillas igual de perfil, para probar el modelo con gente que no vio.

---

## 1. Integración y demo (QUECHO)
- [x] Subir los arreglos de MediaPipe al repo.
- [ ] Verificar en su compu que `pytest` pase y que la demo corra con webcam (`--source 0`); confirmar que el
      modelo de pose se descarga solo.
- [ ] Cuando haya `features.csv`, ajustar los umbrales de `src/exercises.py` viendo las distribuciones.
- [ ] Revisar PRs del equipo.

## 2. Datos públicos
- [ ] **Hoy:** pedir acceso a QEVD, Fitness-AQA y FLEX; escribir a los autores de IMCD (plancha con cadera alta/baja).
      Links en `docs/DATASETS.md`.
- [ ] Descargar el dataset de Mendeley (7 ejercicios, CC BY 4.0).
- [ ] Escribir `src/import_mendeley.py`: tomar **solo la vista lateral** de push-up y squat y copiarlos a
      `data/raw/lagartija/{correcta,incorrecta}/` y `data/raw/sentadilla/{correcta,incorrecta}/` con el nombre
      `<sujeto>_<n>.mp4`. (Mendeley solo dice buena/mala, así que van a `incorrecta/` sin tipo de error.)
- [ ] Revisar EC3D: ¿trae videos o solo poses? Si son poses, proponer cómo meterlas (sin MediaPipe).
- [ ] Tabla para el reporte: dataset, # videos usados, # personas, licencia.

## 3. Datos propios (plancha)
- [ ] Mandar las instrucciones de grabación al grupo (pueden copiarse de `docs/DATASETS.md`).
- [ ] Hoja de consentimiento sencilla para quien salga en video.
- [ ] Juntar los videos de plancha de los 5 y revisar cada uno: de perfil, cuerpo completo, el error bien marcado.
- [ ] Acomodarlos en `data/raw/plancha/{correcta,incorrecta_cadera_caida,incorrecta_cadera_alta}/` según `data/README.md`.
- [ ] Si alguien grabó lagartija o sentadilla, guardarlos aparte como conjunto de prueba.

## 4. Entrenamiento
- [ ] Mientras llegan los videos: correr `pytest` y entender `train.py` con el CSV sintético de `tests/test_pipeline.py`.
- [ ] `python src/extract_features.py` → `data/processed/features.csv`.
- [ ] Por ejercicio: `train.py --model rf` y `--model mlp`. Guardar los reportes (precision, recall, F1, matriz de confusión).
- [ ] Si hay videos propios de lagartija o sentadilla: entrenar con Mendeley y evaluar con los nuestros.
- [ ] Plancha: probar también la clasificación por `tipo_error` (cadera caída vs alta).
- [ ] Extra si alcanza: LSTM/GRU sobre la secuencia de ángulos.

## 5. Reporte
- [ ] Estructura: introducción, estado del arte (Pose Trainer, EC3D, Fitness-AQA, QEVD), metodología
      (MediaPipe → ángulos → ventanas → clasificador), datasets, experimentos, resultados, conclusiones.
- [ ] Diagrama del pipeline y explicación de cada feature (ángulo de codo, alineación del cuerpo, desviación de cadera, etc.).
- [ ] Explicar por qué se graba de perfil (ángulos 2D) y por qué se valida **por persona** (GroupKFold).
- [ ] Explicar de dónde sale cada ejercicio: Mendeley para lagartija y sentadilla, grabación propia para plancha.
- [ ] Ir llenando resultados conforme el rol 4 los entregue; presentación al final.

---

## Orden sugerido

1. **Días 1-2:** todos instalan y corren `pytest`; rol 2 pide accesos y baja Mendeley; rol 3 manda instrucciones.
2. **Días 3-5:** todos graban plancha; rol 2 convierte Mendeley; rol 5 escribe intro, estado del arte y metodología.
3. **Semana 2:** rol 4 entrena y compara; QUECHO ajusta reglas y la demo; rol 5 mete resultados.
4. **Cierre:** demo en vivo + reporte + presentación.
