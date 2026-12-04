# Reparto de tareas (5 integrantes)

Requisitos de la práctica: tres ejercicios · bien hecho / mal hecho · MediaPipe para sacar los vectores de la
persona · mínimo 500 muestras por ejercicio · cámara lista · **solo MLP**.

Que cada quien trabaje en su propia rama y abra Pull Request; el integrador revisa y hace merge.

| # | Rol | Responsable | Entregables |
|---|---|---|---|
| 1 | **Integración y demo** | QUECHO | Repo funcionando, revisar PRs, demo con la cámara |
| 2 | **Datos** | _por asignar_ | QEVD en el Drive, ≥500 muestras por ejercicio, revisar clips |
| 3 | **Videos propios** | _por asignar_ | Juntar y revisar los videos de prueba de los 5 (de frente) |
| 4 | **Entrenamiento** | _por asignar_ | Sacar vectores con MediaPipe heavy y entrenar la MLP; tablas y matrices de confusión |
| 5 | **Reporte** | _por asignar_ | Documento, metodología, resultados, presentación |

## Todos

- [ ] `git pull` → `pip install -r requirements.txt` → `pytest` (deben pasar todas).
- [ ] Grabarse **de frente**, cuerpo completo, cámara a ~2-3 m (detalle en `data/README.md`):
      plancha **sobre antebrazos** (~3 bien, ~2 cadera caída, ~2 cadera alta); opcional lagartija y sentadilla.
- [ ] Nombrar los videos con tu prefijo (`miguel_001.mp4`) y ponerlos en la carpeta de su clase.
- [ ] Subir los videos al Drive del equipo (**no a GitHub**).

---

## 1. Integración y demo (QUECHO)
- [ ] Correr `notebooks/entrenar_colab.ipynb` completo con MediaPipe heavy.
- [ ] Probar la cámara con cada ejercicio (paso 6 del notebook o `python src/predict_realtime.py --exercise plancha`)
      y grabar un respaldo con `--save demo.mp4`.
- [ ] Revisar PRs del equipo.

## 2. Datos
- [ ] Confirmar que cada ejercicio tiene **≥500 muestras** (lo imprime la extracción al terminar).
- [ ] Si alguna clase tiene pocos clips (lagartija con cadera caída: 66), agregar más de QEVD.
- [ ] Revisar ~10 clips por clase: que se vea el cuerpo completo y que la etiqueta sea correcta.
- [ ] Tabla para el reporte: # videos y # muestras por clase, licencia de QEVD.

## 3. Videos propios (prueba)
- [ ] Mandar al grupo las instrucciones de grabación de `data/README.md`.
- [ ] Juntar los videos de los 5, revisar que se vea el cuerpo completo y acomodarlos en su clase.
- [ ] Guardarlos también aparte (`data/prueba/`, misma estructura) para evaluar la MLP solo con ellos.

## 4. Entrenamiento
- [ ] Sacar los vectores con MediaPipe heavy (paso 3 del notebook; con checkpoint, se puede cortar y continuar).
- [ ] `python src/train_mlp.py` (bien / mal hecho) y `--target tipo_error` (qué error es).
- [ ] Experimento para el reporte: `--entrada angulos` (MLP solo con ángulos) contra la MLP con coordenadas.
- [ ] Prueba honesta con los videos propios:
      `extract_features.py --raw data/prueba --out data/processed/prueba.csv` y evaluar la MLP con ellos.
- [ ] Guardar para el reporte `results/resultados_label.csv` y los reportes con matriz de confusión.

## 5. Reporte
- [ ] Introducción, metodología (MediaPipe heavy → vector de la persona → ventana de 2 s → MLP), datos,
      experimentos, resultados, conclusiones.
- [ ] Explicar el vector de la persona (ángulos + coordenadas 3D de 12 articulaciones) y la arquitectura de la MLP.
- [ ] Explicar por qué F1 macro, pesos por clase y validación separando por video.
- [ ] Limitaciones (ver `docs/RESULTADOS.md`). Presentación al final.
