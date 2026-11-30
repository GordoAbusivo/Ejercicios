# Reparto de tareas (5 integrantes)

Idea: **cada quien tiene un rol principal**, pero **los 5 graban videos** (cada persona es un sujeto
de prueba y sin al menos 3 personas no se puede evaluar bien).

Que cada quien trabaje en su propia rama y abra Pull Request; el integrador revisa y hace merge.

| # | Rol | Responsable | Entregables |
|---|---|---|---|
| 1 | **Integración y demo** | QUECHO | Repo funcionando, revisar PRs, `predict_realtime.py` con webcam, ajuste de reglas en `exercises.py` |
| 2 | **Datos públicos** | _por asignar_ | Descargar datasets, script de conversión a `data/raw/`, pedir accesos |
| 3 | **Datos propios** | _por asignar_ | Protocolo de grabación, coordinar que los 5 graben, revisar y etiquetar |
| 4 | **Entrenamiento** | _por asignar_ | Correr `extract_features.py` + `train.py`, comparar modelos, tablas y gráficas |
| 5 | **Reporte** | _por asignar_ | Documento, marco teórico, metodología, presentación |

---

## 1. Integración y demo (QUECHO)
- [ ] Subir los arreglos de MediaPipe al repo (rama `fix/mediapipe-tasks`) y avisar que hagan `git pull`.
- [ ] Verificar en su compu que `pytest` pase y que la demo corra con webcam (`--source 0`).
- [ ] Cuando haya `features.csv`, ajustar los umbrales de `src/exercises.py` viendo las distribuciones.
- [ ] Revisar PRs del equipo.

## 2. Datos públicos
- [ ] **Hoy:** pedir acceso a QEVD, Fitness-AQA y FLEX; escribir a los autores de IMCD (plancha). Ver `docs/DATASETS.md`.
- [ ] Descargar el dataset de Mendeley (7 ejercicios, CC BY 4.0).
- [ ] Escribir `src/import_mendeley.py`: tomar solo la **vista lateral** de push-up y squat y copiarlos a
      `data/raw/lagartija/{correcta,incorrecta}/` y `data/raw/sentadilla/...` con el nombre `<sujeto>_<n>.mp4`.
      (Mendeley solo dice buena/mala, así que van a `incorrecta/` sin tipo de error.)
- [ ] Revisar EC3D: ¿trae videos o solo poses? Si son poses, proponer cómo meterlas (sin MediaPipe).
- [ ] Tabla para el reporte: dataset, # videos usados, # personas, licencia.

## 3. Datos propios
- [ ] Escribir el protocolo (1 página): cámara de perfil a ~2-3 m, cuerpo completo, buena luz, 10-20 s por video.
- [ ] Hoja de consentimiento sencilla para quien salga en video.
- [ ] Organizar que los 5 graben: por ejercicio, ~5 correctos + ~3 por cada error
      (lagartija: cadera caída, cadera alta, no baja · sentadilla: poca profundidad, torso inclinado · plancha: cadera caída, cadera alta).
- [ ] Revisar cada video (que se vea el cuerpo completo) y acomodarlo según `data/README.md`.
- [ ] Compartir los videos por Drive (**no por GitHub**).

## 4. Entrenamiento
- [ ] Mientras llegan los videos: correr `pytest` y entender `train.py` con el CSV sintético de `tests/test_pipeline.py`.
- [ ] `python src/extract_features.py` → `data/processed/features.csv`.
- [ ] Por ejercicio: `train.py --model rf` y `--model mlp`. Guardar los reportes (precision, recall, F1, matriz de confusión).
- [ ] Experimentos para el reporte: (a) solo datos propios, (b) propios + públicos, (c) RF vs MLP.
- [ ] Extra si alcanza: clasificación multiclase por `tipo_error`, o LSTM/GRU sobre la secuencia de ángulos.

## 5. Reporte
- [ ] Estructura: introducción, estado del arte (Pose Trainer, EC3D, Fitness-AQA, QEVD), metodología
      (MediaPipe → ángulos → ventanas → clasificador), datasets, experimentos, resultados, conclusiones.
- [ ] Diagrama del pipeline y explicación de cada feature (ángulo de codo, alineación del cuerpo, desviación de cadera, etc.).
- [ ] Explicar por qué se valida **por persona** (GroupKFold).
- [ ] Ir llenando resultados conforme el rol 4 los entregue; presentación al final.

---

## Orden sugerido

1. **Arranque (días 1-2):** Mike sube los arreglos; rol 2 pide accesos; rol 3 manda el protocolo; los 5 instalan y corren `pytest`.
2. **Datos (días 3-7):** todos graban; rol 2 convierte Mendeley; rol 5 escribe intro, estado del arte y metodología.
3. **Modelos (semana 2):** rol 4 entrena y compara; Mike ajusta reglas y la demo; rol 5 mete resultados.
4. **Cierre:** demo en vivo + reporte + presentación.
