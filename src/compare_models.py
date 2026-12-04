"""Compara varios clasificadores por ejercicio, elige el mejor y lo guarda para la demo.

  python src/compare_models.py                                  # los 3 ejercicios, correcta/incorrecta
  python src/compare_models.py --exercise plancha
  python src/compare_models.py --target tipo_error              # qué error es (multiclase)
  python src/compare_models.py --models rf hgb svm              # solo algunos modelos

Para cada ejercicio hace validación cruzada separando por "sujeto" (prefijo del archivo):
las ventanas de un mismo video nunca quedan a la vez en entrenamiento y en prueba.
Se elige el modelo con mejor F1 macro (pesa igual cada clase, aunque estén desbalanceadas).

Salidas:
  results/comparacion_<target>.csv            tabla con las métricas de todos los modelos
  results/<ejercicio>_<target>_reporte.txt    reporte y matriz de confusión del mejor
  models/<ejercicio>_mejor.joblib             mejor modelo correcta/incorrecta (para la demo)
  models/<ejercicio>_errores.joblib           mejor modelo de tipo de error (si --target tipo_error)
"""
import argparse
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

from config import STRIDE_FRAMES, TARGET_FPS, WINDOW_FRAMES
from features import EXERCISES, aggregate_names

class MLPBalanceada(ClassifierMixin, BaseEstimator):
    """MLPClassifier no acepta class_weight: sin compensar, casi nunca predice la clase minoritaria
    ("correcta"). Aquí se sobremuestrea la clase minoritaria antes de entrenar."""

    def __init__(self, hidden_layer_sizes=(64, 32), alpha=1e-3, random_state=42):
        self.hidden_layer_sizes, self.alpha, self.random_state = hidden_layer_sizes, alpha, random_state

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        rng = np.random.default_rng(self.random_state)
        n = np.bincount(y).max() if np.issubdtype(y.dtype, np.integer) else max(np.unique(y, return_counts=True)[1])
        idx = np.concatenate([rng.choice(np.where(y == c)[0], n, replace=True) for c in np.unique(y)])
        self.model_ = make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=self.hidden_layer_sizes, alpha=self.alpha, max_iter=600,
            early_stopping=True, random_state=self.random_state))
        self.model_.fit(X[idx], y[idx])
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(np.asarray(X))

    def predict(self, X):
        return self.model_.predict(np.asarray(X))


MODELS = {
    "logreg": ("Regresión logística",
               lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))),
    "knn": ("K-NN (k=7)",
            lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7))),
    "svm": ("SVM (kernel RBF)",
            lambda: make_pipeline(StandardScaler(), CalibratedClassifierCV(
                SVC(C=3, class_weight="balanced", random_state=42), cv=3, ensemble=False))),
    "rf": ("Random Forest",
           lambda: RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=42)),
    "hgb": ("Gradient Boosting",
            lambda: HistGradientBoostingClassifier(class_weight="balanced", random_state=42)),
    "mlp": ("Red neuronal MLP", lambda: MLPBalanceada(hidden_layer_sizes=(64, 32), alpha=1e-3)),
}


def make_target(df, target):
    if target == "label":
        y = df.label.map({1: "correcta", 0: "incorrecta"})
    else:
        y = df.tipo_error.fillna("").astype(str).replace("", "correcta")
        y = y.where(df.label == 0, "correcta")
    return y


def make_cv(groups, y, n_splits=5):
    if groups.nunique() >= 3:
        return GroupKFold(n_splits=min(n_splits, groups.nunique())), "por sujeto"
    return StratifiedKFold(n_splits=min(3, y.value_counts().min()), shuffle=True, random_state=42), \
        "mezclando sujetos (optimista)"


def compare_exercise(df, exercise, target, model_keys, out_models, out_results):
    df = df[df.ejercicio == exercise]
    cols = aggregate_names(exercise)
    df = df.dropna(subset=cols)
    if df.empty:
        print(f"\n### {exercise}: sin datos, se omite")
        return []
    y = make_target(df, target)
    if y.nunique() < 2:
        print(f"\n### {exercise}: solo hay una clase ({y.iloc[0]}), se omite")
        return []
    X, groups = df[cols], df.sujeto.astype(str)
    cv, como = make_cv(groups, y)
    # Las clases se entrenan como números (0, 1, 2…) y los nombres se guardan aparte: algunas versiones
    # de scikit-learn truenan con etiquetas de texto (p. ej. la MLP con early_stopping).
    enc = LabelEncoder().fit(y)
    y_num = enc.transform(y)

    print(f"\n### {exercise} — {len(df)} ventanas de {df.video.nunique()} videos, validación {como}")
    print("    clases:", ", ".join(f"{k}={v}" for k, v in y.value_counts().items()))
    if groups.nunique() >= 0.9 * df.video.nunique():
        print("    AVISO: cada video es su propio 'sujeto' (QEVD no dice quién es la persona): las métricas\n"
              "           pueden salir optimistas. La prueba honesta son los videos propios.")

    rows, preds = [], {}
    for key in model_keys:
        nombre, build = MODELS[key]
        t0 = time.time()
        pred = enc.inverse_transform(cross_val_predict(build(), X, y_num, cv=cv, groups=groups))
        preds[key] = pred
        rows.append(dict(ejercicio=exercise, target=target, modelo=key, nombre=nombre,
                         f1_macro=f1_score(y, pred, average="macro"),
                         balanced_acc=balanced_accuracy_score(y, pred),
                         accuracy=accuracy_score(y, pred),
                         segundos=time.time() - t0))
        r = rows[-1]
        print(f"    {nombre:22s} F1={r['f1_macro']:.3f}  bal_acc={r['balanced_acc']:.3f}  "
              f"acc={r['accuracy']:.3f}  ({r['segundos']:.1f}s)")

    best = max(rows, key=lambda r: r["f1_macro"])
    for r in rows:
        r["elegido"] = r is best
    key = best["modelo"]
    labels = sorted(y.unique())
    reporte = (f"{exercise} | target={target} | mejor modelo: {best['nombre']} ({key})\n"
               f"Validación cruzada {como}\n\n"
               + classification_report(y, preds[key], labels=labels, zero_division=0)
               + "\nMatriz de confusión (filas = real, columnas = predicho)\n"
               + pd.DataFrame(confusion_matrix(y, preds[key], labels=labels),
                              index=labels, columns=labels).to_string() + "\n")
    out_results.mkdir(parents=True, exist_ok=True)
    (out_results / f"{exercise}_{target}_reporte.txt").write_text(reporte, encoding="utf-8")
    print(f"    → mejor: {best['nombre']} (F1 macro {best['f1_macro']:.3f})")

    model = MODELS[key][1]()
    model.fit(X, y_num)
    out_models.mkdir(parents=True, exist_ok=True)
    path = out_models / f"{exercise}_{'mejor' if target == 'label' else 'errores'}.joblib"
    joblib.dump({"model": model, "columns": cols, "exercise": exercise, "target": target,
                 "classes": [str(c) for c in enc.classes_], "model_name": best["nombre"],
                 "f1_macro": best["f1_macro"], "window": WINDOW_FRAMES, "fps": TARGET_FPS,
                 "stride": STRIDE_FRAMES}, path)
    print(f"    guardado: {path}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/processed/features.csv")
    ap.add_argument("--exercise", choices=EXERCISES, default=None, help="por defecto, todos")
    ap.add_argument("--target", choices=["label", "tipo_error"], default="label",
                    help="label = correcta/incorrecta; tipo_error = qué error es")
    ap.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    ap.add_argument("--out-models", default="models")
    ap.add_argument("--out-results", default="results")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    ejercicios = [args.exercise] if args.exercise else [e for e in EXERCISES if e in set(df.ejercicio)]
    rows = []
    for ex in ejercicios:
        rows += compare_exercise(df, ex, args.target, args.models,
                                 Path(args.out_models), Path(args.out_results))
    if not rows:
        raise SystemExit("No hubo nada que comparar (revisa el CSV).")
    tabla = pd.DataFrame(rows)
    out = Path(args.out_results) / f"comparacion_{args.target}.csv"
    if out.exists():   # conservar las filas de train_cnn.py / train_mlp.py de corridas anteriores
        prev = pd.read_csv(out)
        prev = prev[prev.modelo.astype(str).str.startswith(("cnn", "mlp_"))]   # CNN y MLP de Keras
        if not prev.empty:
            tabla = pd.concat([tabla, prev], ignore_index=True)
            tabla["elegido"] = tabla.groupby("ejercicio").f1_macro.transform("max").eq(tabla.f1_macro)
    tabla.to_csv(out, index=False)
    print(f"\nTabla completa: {out}\n")
    print(tabla.pivot(index="nombre", columns="ejercicio", values="f1_macro").round(3).to_string())


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
