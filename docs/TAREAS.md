# Reparto de tareas (5 integrantes)

**Cambio de plan (2 dic):** ya tenemos **1,943 clips de QEVD** clasificados en el Drive (los tres ejercicios
con sus errores). Vienen grabados **de frente**, así que el código ahora usa coordenadas **3D** de MediaPipe
y los videos propios también se graban **de frente**. Los videos propios ya no son la fuente principal:
sirven de prueba con gente que el modelo no vio.

Que cada quien trabaje en su propia rama y abra Pull Request; el integrador revisa y hace merge.

| # | Rol | Responsable | Entregables |
|---|---|---|---|
| 1 | **Integración y demo** | QUECHO | Repo funcionando, revisar PRs, `predict_realtime.py` con webcam, ajuste de reglas en `exercises.py` |
| 2 | **Datos públicos** | _por asignar_ | QEVD en `data/raw/`, revisar calidad de clips, buscar ID de participante en el JSON |
| 3 | **Datos propios** | _por asignar_ | Juntar y revisar los videos de prueba de los 5 (de frente) |
| 4 | **Entrenamiento** | _por asignar_ | Correr `extract_features.py` + `train.py`, comparar modelos, tablas y gráficas |
| 5 | **Reporte** | _por asignar_ | Documento, marco teórico, metodología, presentación |

## Todos

- [ ] `git pull` → `pip install -r requirements.txt` → `pytest` (deben pasar todas).
- [ ] Bajar la carpeta del Drive y copiar `Lagartijas/`, `Sentadillas/` y `Plancha/` a `data/raw/` (no hace falta renombrar).
- [ ] Grabarse **de frente**, cuerpo completo, cámara a ~2-3 m (detalle en `data/README.md`):
      plancha **sobre antebrazos** (~3 correctas, ~2 cadera caída, ~2 cadera alta); opcional lagartija y sentadilla.
- [ ] Nombrar los videos con tu prefijo (`miguel_001.mp4`) y ponerlos en la carpeta de su clase.
      Una carpeta con tu nombre dentro de `Plancha/` **se ignora**.
- [ ] Subir los videos al Drive del equipo (**no a GitHub**).

---

## 1. Integración y demo (QUECHO)
- [x] Subir los arreglos de MediaPipe al repo.
- [x] Cambiar los features a 3D para que funcionen con los clips de frente de QEVD.
- [ ] En su compu: `pytest`, y `python src/extract_features.py --exercise plancha` con unos cuantos clips para
      confirmar que el modelo de pose se baja y que salen ventanas.
- [ ] Probar la demo con webcam, de frente: `python src/predict_realtime.py --exercise plancha`
      (usa `models/plancha_mejor.joblib`); grabar un respaldo con `--save demo.mp4`.
- [ ] Con `features.csv`, ajustar los umbrales de `src/exercises.py` viendo las distribuciones por clase.
- [ ] Revisar PRs del equipo.

## 2. Datos públicos (QEVD)
- [x] Descargar QEVD y separar lagartija, sentadilla y plancha por clase.
- [ ] Buscar en `fine_grained_labels.json` si hay un campo de participante o sesión. Si lo hay, renombrar los
      clips con ese prefijo (`<participante>_<n>.mp4`) para que la validación por persona sea real.
- [ ] Revisar ~10 clips por clase: que se vea el cuerpo completo y que la etiqueta sea correcta. Anotar en el
      reporte cuántos se descartaron.
- [ ] Tabla para el reporte: dataset, # clips por clase, licencia.

## 3. Datos propios (prueba)
- [ ] Mandar al grupo las instrucciones de grabación de `data/README.md` (**de frente**, plancha sobre antebrazos).
- [ ] Juntar los videos de los 5, revisar que se vea el cuerpo completo y acomodarlos en su clase con el prefijo
      de cada persona.
- [ ] Guardarlos también aparte (`data/prueba/`, misma estructura) para evaluar el modelo solo con ellos.

## 4. Entrenamiento
- [ ] Correr `notebooks/entrenar_colab.ipynb` en Colab (lee los videos del Drive, extrae features y compara modelos).
      O en local: `python src/extract_features.py --workers 4` y luego `python src/compare_models.py`.
- [ ] Revisar la tabla de `results/comparacion_label.csv`: 6 modelos por ejercicio, se elige el de mejor F1 macro.
- [ ] `python src/compare_models.py --target tipo_error` para el modelo que dice qué error es.
- [ ] **CNN 1D (requisito):** `python src/train_cnn.py` y `--target tipo_error`; queda en la misma tabla que los
      clásicos. Experimento extra: `--entrada completa` (con coordenadas 3D) y comparar.
- [ ] Guardar para el reporte la gráfica y los reportes de `results/` (precision, recall, F1, matriz de confusión).
- [ ] **Prueba honesta:** entrenar solo con QEVD y evaluar con los videos propios
      (`extract_features.py --raw data/prueba --out data/processed/prueba.csv`).
- [ ] Extra si alcanza: LSTM/GRU sobre la secuencia y compararla contra la CNN.

## 5. Reporte
- [ ] Estructura: introducción, estado del arte (Pose Trainer, EC3D, Fitness-AQA, QEVD), metodología
      (MediaPipe → coordenadas 3D → ángulos → ventanas → modelos clásicos y CNN 1D), datasets, experimentos, resultados, conclusiones.
- [ ] Explicar por qué se usan **coordenadas 3D** (QEVD está de frente; en 2D la perspectiva deforma los ángulos).
- [ ] Explicar la arquitectura de la CNN 1D (capas de `train_cnn.py`) y por qué recibe ángulos y no píxeles.
- [ ] Explicar la validación por persona y su límite con QEVD (los clips no dicen quién es la persona).
- [ ] Limitación: "espalda curva" no se mide bien (MediaPipe no da puntos de la columna).
- [ ] Ir llenando resultados conforme el rol 4 los entregue; presentación al final.

---

## Orden sugerido

1. **Ya:** todos bajan QEVD a `data/raw/` y corren `pytest`; QUECHO prueba la extracción con unos clips.
2. **Días 1-3:** rol 4 extrae features de todo QEVD y entrena; todos graban sus videos de prueba (de frente).
3. **Días 4-7:** prueba con videos propios, ajuste de reglas y demo; rol 5 mete resultados.
4. **Cierre:** demo en vivo + reporte + presentación.
