"""CNN 1D sobre la secuencia de cuadros (Keras / TensorFlow).

  python src/train_cnn.py                                # los 3 ejercicios, correcta/incorrecta
  python src/train_cnn.py --exercise plancha
  python src/train_cnn.py --target tipo_error            # qué error es
  python src/train_cnn.py --epochs 80 --folds 5
  python src/train_cnn.py --entrada completa             # + coordenadas 3D de 12 articulaciones

Entrada: data/processed/secuencias.npz (lo crea extract_features.py). Cada ejemplo es una ventana
de 30 cuadros (2 s). Las convoluciones recorren el TIEMPO: aprenden patrones de movimiento
(p. ej. la cadera que se va cayendo) en lugar de los resúmenes fijos (mín, máx, media…) que usan
los modelos clásicos.

  --entrada features  (por defecto) cada cuadro = features del ejercicio (ángulos, desviación de cadera…)
  --entrada completa  además las coordenadas 3D de 12 articulaciones. Ojo: las coordenadas dependen
                      de la estatura y complexión de cada persona, así que la red puede "aprenderse a
                      las personas" en vez de la postura; compárenlo contra la entrada por defecto.

Arquitectura:
  Normalización → Conv1D(64,5) → BN → Conv1D(64,5) → MaxPool → Conv1D(128,3) → BN
  → GlobalAveragePooling → Dropout → Dense(64) → Dropout → Softmax

Se evalúa igual que compare_models.py (validación cruzada por sujeto, F1 macro) y su fila se
agrega a results/comparacion_<target>.csv para compararla contra los modelos clásicos.

Salidas:
  models/<ejercicio>_cnn.keras (+ .json con clases y metadatos)          target=label
  models/<ejercicio>_cnn_errores.keras (+ .json)                         target=tipo_error
  (con --entrada completa: <ejercicio>_cnn_completa[_errores].keras)
  results/<ejercicio>_<target>_cnn_reporte.txt
"""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight

from config import TARGET_FPS, WINDOW_FRAMES
from features import EXERCISES, FEATURES, sequence_names


def load(npz, exercise, target, entrada="features"):
    d = np.load(npz, allow_pickle=False)
    if f"{exercise}_X" not in d:
        return None
    X = d[f"{exercise}_X"].astype("float32")
    if entrada == "features":
        X = X[:, :, :len(FEATURES[exercise])]
    label = d[f"{exercise}_label"].astype(int)
    err = d[f"{exercise}_tipo_error"].astype(str)
    if target == "label":
        y = np.where(label == 1, "correcta", "incorrecta")
    else:
        y = np.where((label == 1) | (err == ""), "correcta", err)
    return X, y.astype(str), d[f"{exercise}_sujeto"].astype(str), d[f"{exercise}_video"].astype(str)


def build_model(n_steps, n_feats, n_classes, X_train):
    import tensorflow as tf
    from tensorflow.keras import layers

    norm = layers.Normalization(axis=-1)
    norm.adapt(X_train.reshape(-1, n_feats))
    inp = layers.Input(shape=(n_steps, n_feats))
    x = norm(inp)
    x = layers.Conv1D(64, 5, padding="same", activation="relu")(x)
    x = layers.BatchNormalization(momentum=0.9)(x)
    x = layers.Conv1D(64, 5, padding="same", activation="relu")(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Conv1D(128, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization(momentum=0.9)(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    model = tf.keras.Model(inp, out, name="cnn1d_ejercicios")
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def fit(X, y_idx, groups, n_classes, epochs, seed=42):
    """Entrena con early stopping sobre un 15 % de sujetos apartados (no ventanas sueltas)."""
    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)
    if len(np.unique(groups)) >= 5:
        tr, va = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed).split(X, y_idx, groups))
    else:
        tr, va = np.arange(len(X)), np.arange(len(X))
    present = np.unique(y_idx[tr])
    w = compute_class_weight("balanced", classes=present, y=y_idx[tr])
    model = build_model(X.shape[1], X.shape[2], n_classes, X[tr])
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
    hist = model.fit(X[tr], y_idx[tr], validation_data=(X[va], y_idx[va]), epochs=epochs,
                     batch_size=32, class_weight=dict(zip(present.tolist(), w)), callbacks=[stop], verbose=0)
    return model, len(hist.history["loss"])


def update_table(path, row):
    """Agrega (o reemplaza) la fila de la CNN en la tabla de compare_models.py."""
    tabla = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if not tabla.empty:
        tabla = tabla[~((tabla.ejercicio == row["ejercicio"]) & (tabla.modelo == row["modelo"]))]
    tabla = pd.concat([tabla, pd.DataFrame([row])], ignore_index=True)
    tabla["elegido"] = tabla.groupby("ejercicio").f1_macro.transform("max").eq(tabla.f1_macro)
    path.parent.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(path, index=False)
    return tabla


def run_exercise(args, exercise):
    data = load(args.npz, exercise, args.target, args.entrada)
    key = "cnn" if args.entrada == "features" else "cnn_completa"
    nombre = "CNN 1D (Keras)" if args.entrada == "features" else "CNN 1D + coordenadas"
    if data is None:
        print(f"\n### {exercise}: no hay secuencias en {args.npz}, se omite")
        return
    X, y, groups, videos = data
    classes = sorted(np.unique(y))
    if len(classes) < 2:
        print(f"\n### {exercise}: solo hay una clase, se omite")
        return
    y_idx = np.array([classes.index(c) for c in y])
    n_groups = len(np.unique(groups))
    print(f"\n### {exercise} — {nombre} | {len(X)} ventanas de {len(np.unique(videos))} videos | "
          f"entrada {X.shape[1]} cuadros x {X.shape[2]} valores")
    print("    clases:", ", ".join(f"{c}={int((y == c).sum())}" for c in classes))

    t0 = time.time()
    if n_groups >= 3:
        cv, como = GroupKFold(n_splits=min(args.folds, n_groups)), "por sujeto"
        splits = list(cv.split(X, y_idx, groups))
    else:
        cv, como = StratifiedKFold(n_splits=3, shuffle=True, random_state=42), "mezclando sujetos (optimista)"
        splits = list(cv.split(X, y_idx))
    pred = np.empty(len(X), dtype=object)
    for k, (tr, te) in enumerate(splits, 1):
        model, ep = fit(X[tr], y_idx[tr], groups[tr], len(classes), args.epochs)
        pred[te] = np.array(classes)[model.predict(X[te], verbose=0).argmax(1)]
        print(f"    fold {k}/{len(splits)}: {ep} épocas, acc={np.mean(pred[te] == y[te]):.3f}")
    pred = pred.astype(str)
    secs = time.time() - t0

    row = dict(ejercicio=exercise, target=args.target, modelo=key, nombre=nombre,
               f1_macro=f1_score(y, pred, average="macro"), balanced_acc=balanced_accuracy_score(y, pred),
               accuracy=accuracy_score(y, pred), segundos=secs)
    print(f"    {nombre:22s} F1={row['f1_macro']:.3f}  bal_acc={row['balanced_acc']:.3f}  "
          f"acc={row['accuracy']:.3f}  ({secs:.0f}s)  validación {como}")

    out_res = Path(args.out_results)
    out_res.mkdir(parents=True, exist_ok=True)
    reporte = (f"{exercise} | target={args.target} | {nombre}\nValidación cruzada {como}\n\n"
               + classification_report(y, pred, labels=classes, zero_division=0)
               + "\nMatriz de confusión (filas = real, columnas = predicho)\n"
               + pd.DataFrame(confusion_matrix(y, pred, labels=classes), index=classes,
                              columns=classes).to_string() + "\n")
    (out_res / f"{exercise}_{args.target}_{key}_reporte.txt").write_text(reporte, encoding="utf-8")
    tabla = update_table(out_res / f"comparacion_{args.target}.csv", row)
    otros = tabla[(tabla.ejercicio == exercise) & (~tabla.modelo.str.startswith(("cnn", "mlp_")))]
    if not otros.empty:
        mejor = otros.loc[otros.f1_macro.idxmax()]
        dif = row["f1_macro"] - mejor.f1_macro
        print(f"    vs mejor clásico ({mejor.nombre}, F1={mejor.f1_macro:.3f}): "
              f"{'GANA la CNN' if dif > 0 else 'gana el clásico'} por {abs(dif):.3f}")

    model, ep = fit(X, y_idx, groups, len(classes), args.epochs)
    out_m = Path(args.out_models)
    out_m.mkdir(parents=True, exist_ok=True)
    base = out_m / f"{exercise}_{key}{'' if args.target == 'label' else '_errores'}"
    model.save(base.with_suffix(".keras"))
    meta = dict(exercise=exercise, target=args.target, classes=classes, model_name=nombre,
                entrada=args.entrada, f1_macro=row["f1_macro"], window=WINDOW_FRAMES, fps=TARGET_FPS,
                inputs=sequence_names(exercise)[:X.shape[2]])
    base.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"    guardado: {base.with_suffix('.keras')} ({ep} épocas)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="data/processed/secuencias.npz")
    ap.add_argument("--exercise", choices=EXERCISES, default=None, help="por defecto, todos")
    ap.add_argument("--target", choices=["label", "tipo_error"], default="label")
    ap.add_argument("--entrada", choices=["features", "completa"], default="features",
                    help="features = ángulos por cuadro; completa = + coordenadas 3D")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out-models", default="models")
    ap.add_argument("--out-results", default="results")
    args = ap.parse_args()
    if not Path(args.npz).exists():
        raise SystemExit(f"No existe {args.npz}. Corre primero extract_features.py.")
    for ex in [args.exercise] if args.exercise else EXERCISES:
        run_exercise(args, ex)


if __name__ == "__main__":
    main()
