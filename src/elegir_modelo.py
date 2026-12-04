"""Elige el mejor modelo de cada ejercicio según las tablas de compare_models.py / train_cnn.py.

  from elegir_modelo import mejores_modelos
  modelo, errores = mejores_modelos('plancha')                 # automático (mejor F1 macro)
  modelo, errores = mejores_modelos('plancha', tipo='clasico') # forzar un tipo

tipo:
  'auto'         el de mejor F1 macro en results/comparacion_label.csv (y _tipo_error.csv para errores)
  'clasico'      <ejercicio>_mejor.joblib / <ejercicio>_errores.joblib
  'cnn'          <ejercicio>_cnn.keras / <ejercicio>_cnn_errores.keras
  'cnn_completa' <ejercicio>_cnn_completa.keras (errores: el mejor disponible)
  'mlp'          <ejercicio>_mlp.keras (MLP con vectores de MediaPipe, train_mlp.py)
  'mlp_angulos'  <ejercicio>_mlp_angulos.keras

Devuelve rutas que existen; si no hay modelo, ('ninguno', None) y la demo usa solo las reglas.
"""
from pathlib import Path

import pandas as pd

TIPOS = ("auto", "clasico", "cnn", "cnn_completa", "mlp", "mlp_angulos")


def _ruta(models, ej, modelo_key, errores=False):
    """Archivo que corresponde a una fila de la tabla (columna `modelo`)."""
    suf = "_errores" if errores else ""
    if modelo_key == "cnn":
        return Path(models) / f"{ej}_cnn{suf}.keras"
    if modelo_key in ("cnn_completa", "mlp_angulos"):
        return Path(models) / f"{ej}_{modelo_key}{suf}.keras"
    if modelo_key in ("mlp_vectores", "mlp_keras"):   # MLP de train_mlp.py (tipo 'mlp')
        return Path(models) / f"{ej}_mlp{suf}.keras"
    return Path(models) / (f"{ej}_errores.joblib" if errores else f"{ej}_mejor.joblib")


def _mejor_de_tabla(tabla_csv, ej, models, errores):
    """Ruta del modelo con mejor F1 macro para el ejercicio, entre los que existan en disco."""
    if not Path(tabla_csv).exists():
        return None
    t = pd.read_csv(tabla_csv)
    t = t[t.ejercicio == ej].sort_values("f1_macro", ascending=False)
    for key in t.modelo:
        p = _ruta(models, ej, key, errores)
        if p.exists():
            return p
    return None


def mejores_modelos(ej, tipo="auto", models="models", results="results"):
    if tipo not in TIPOS:
        raise ValueError(f"tipo debe ser uno de {TIPOS}")
    if tipo == "auto":
        m = _mejor_de_tabla(Path(results) / "comparacion_label.csv", ej, models, False)
        e = _mejor_de_tabla(Path(results) / "comparacion_tipo_error.csv", ej, models, True)
    else:
        key = "mlp_vectores" if tipo == "mlp" else tipo
        m = _ruta(models, ej, key)
        e = _ruta(models, ej, key, errores=True)
        if not e.exists():   # p. ej. no hay CNN completa de errores: usar el mejor disponible
            e = _mejor_de_tabla(Path(results) / "comparacion_tipo_error.csv", ej, models, True)
    # respaldo: si la tabla no está, el mejor clásico
    if m is None or not Path(m).exists():
        m = _ruta(models, ej, "clasico")
    if e is None or not Path(e).exists():
        e = _ruta(models, ej, "clasico", errores=True)
    return (str(m) if Path(m).exists() else "ninguno"), (str(e) if Path(e).exists() else None)
