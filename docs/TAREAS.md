# Reparto de tareas (5 integrantes)

Requisitos de la práctica: tres ejercicios · bien hecho / mal hecho · MediaPipe para sacar los vectores de la
persona · mínimo 500 muestras por ejercicio · dataset grabado con la cámara · cámara lista · **solo MLP**.

Que cada quien trabaje en su propia rama y abra Pull Request; el integrador revisa y hace merge.

| # | Rol | Responsable | Entregables |
|---|---|---|---|
| 1 | **Integración y demo** | QUECHO | Repo funcionando, revisar PRs, demo con la cámara |
| 2 | **Coordinar la grabación** | _por asignar_ | Lugar y acomodo de la cámara, que los 5 graben, revisar tomas, ≥500 muestras |
| 3 | **Datos en el Drive** | _por asignar_ | Juntar los videos en `Ejercicios/Propios/` del Drive con la estructura correcta |
| 4 | **Entrenamiento** | _por asignar_ | Sacar vectores con MediaPipe heavy y entrenar la MLP; tablas y matrices de confusión |
| 5 | **Reporte** | _por asignar_ | Documento, metodología, resultados, presentación |

## Todos: grabarse (≈ 6-7 minutos cada quien)

- [ ] `git pull` → `pip install -r requirements.txt` → `pytest`.
- [ ] Cámara **fija y de lado**, a la altura de la cadera (más baja para lagartija y plancha), a 2-3 m,
      cuerpo completo a cuadro. **El mismo acomodo para todos** (y para la demo).
- [ ] Grabar con `python src/grabar.py --exercise <ejercicio> --clase <clase> --persona <tu_nombre>`
      (ESPACIO = toma de 20 s). Tomas por persona:
      - lagartija: correcta 3 · cadera caída 1 · cadera alta 1 · no baja 1
      - sentadilla: correcta 3 · poca profundidad 1 · espalda curva 1 · rodillas adelante 1
      - plancha (sobre antebrazos): correcta 3 · cadera caída 2 · cadera alta 2
- [ ] Usar siempre el mismo `--persona`. Si alguna toma dice "casi no se ve el cuerpo", repetirla.
- [ ] Subir tu carpeta `data/raw/` al Drive del equipo, en `Ejercicios/Propios/` (**no a GitHub**).

---

## 1. Integración y demo (QUECHO)
- [ ] Cuando estén los videos en el Drive: correr `notebooks/entrenar_colab.ipynb` (MediaPipe heavy → MLP).
- [ ] Probar la cámara con cada ejercicio, con el mismo acomodo que al grabar, y grabar un respaldo con `--save`.
- [ ] Revisar PRs del equipo.

## 2. Coordinar la grabación
- [ ] Elegir lugar, luz y posición de la cámara (marcar en el piso dónde va la cámara y dónde la persona).
- [ ] Que los 5 graben sus 19 tomas; revisar con `python src/grabar.py --conteo` que cada ejercicio pase de 500.
- [ ] Revisar unas tomas de cada quien: cuerpo completo y el error bien hecho (que se note).

## 3. Datos en el Drive
- [ ] Juntar los videos en `Ejercicios/Propios/<ejercicio>/<clase>/` del Drive (misma estructura que `data/README.md`).
- [ ] Revisar que los nombres sean `<persona>_<n>.mp4` y que no haya videos en carpetas equivocadas.
- [ ] Tabla para el reporte: # videos y # muestras por clase y por persona.

## 4. Entrenamiento
- [ ] Correr el notebook: saca los vectores con MediaPipe heavy y entrena la MLP (bien/mal hecho y tipo de error).
- [ ] Experimento: MLP solo con ángulos (`--entrada angulos`) contra la MLP con vectores completos.
- [ ] Opcional: probar agregando los clips de QEVD (`USAR_QEVD = True`) y comparar.
- [ ] Guardar para el reporte `results/resultados_label.csv`, las gráficas y los reportes con matriz de confusión.

## 5. Reporte
- [ ] Introducción, metodología (cámara de lado → MediaPipe heavy → vector de la persona → ventana de 2 s → MLP),
      dataset (cómo se grabó, cuántas muestras), experimentos, resultados, conclusiones.
- [ ] Explicar el vector de la persona (ángulos + posición 2D de 12 articulaciones + visibilidad) y la arquitectura de la MLP.
- [ ] Explicar por qué F1 macro, pesos por clase y validación separando por persona.
- [ ] Limitaciones (ver `docs/RESULTADOS.md`). Presentación al final.
