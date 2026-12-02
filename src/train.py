"""Entrena un clasificador correcta/incorrecta por ejercicio.

  python src/train.py --exercise lagartija --model rf
  python src/train.py --exercise sentadilla --model mlp
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import STRIDE_FRAMES, TARGET_FPS, WINDOW_FRAMES
from features import EXERCISES, aggregate_names


def build_model(kind):
    if kind == "rf":
        return RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42)
    return make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1000, random_state=42),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exercise", required=True, choices=EXERCISES)
    ap.add_argument("--model", default="rf", choices=["rf", "mlp"])
    ap.add_argument("--csv", default="data/processed/features.csv")
    ap.add_argument("--out", default="models")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df = df[df.ejercicio == args.exercise]
    if df.label.nunique() < 2:
        raise SystemExit("Necesitas videos de AMBAS clases (correcta e incorrecta).")
    cols = aggregate_names(args.exercise)
    X, y, groups = df[cols], df.label, df.sujeto

    print(f"{len(df)} ventanas | correctas={int((y == 1).sum())} incorrectas={int((y == 0).sum())} "
          f"| sujetos={groups.nunique()}")
    if groups.nunique() >= 0.9 * df.video.nunique():
        print("AVISO: casi cada video tiene su propio 'sujeto' (pasa con QEVD, cuyos archivos no dicen\n"
              "       quién es la persona). Si una misma persona aparece en varios videos, la validación\n"
              "       sale optimista. Para una prueba honesta, evalúa también con videos propios.")

    model = build_model(args.model)
    if groups.nunique() >= 3:
        cv = GroupKFold(n_splits=min(5, groups.nunique()))
        pred = cross_val_predict(model, X, y, cv=cv, groups=groups)
        print("Validación cruzada separando por PERSONA (la que importa):")
    else:
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        pred = cross_val_predict(model, X, y, cv=cv)
        print("AVISO: <3 personas, la validación mezcla personas y sale optimista.")

    print(classification_report(y, pred, target_names=["incorrecta", "correcta"]))
    print("Matriz de confusión [filas=real, cols=pred]:\n", confusion_matrix(y, pred))

    model.fit(X, y)
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    path = out / f"{args.exercise}_{args.model}.joblib"
    joblib.dump({"model": model, "columns": cols, "exercise": args.exercise,
                 "window": WINDOW_FRAMES, "fps": TARGET_FPS, "stride": STRIDE_FRAMES}, path)
    print(f"Modelo guardado en {path}")


if __name__ == "__main__":
    main()
