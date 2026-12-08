"""MLP (Keras) con los vectores de MediaPipe: el modelo principal de la práctica.

  python src/train_mlp.py                              # los 3 ejercicios, bien / mal hecho
  python src/train_mlp.py --exercise plancha
  python src/train_mlp.py --entrada angulos            # solo ángulos (sin coordenadas)
  python src/train_mlp.py --target tipo_error          # qué error es (opcional)

Entrada: data/processed/secuencias.npz (lo crea extract_features.py). Cada muestra es una ventana
de 30 cuadros (2 s); cada cuadro trae los vectores de la persona que da MediaPipe:
  --entrada vectores (por defecto)  ángulos del ejercicio + coordenadas 3D de 12 articulaciones
                                    (hombros, codos, muñecas, caderas, rodillas, tobillos)
                                    + visibilidad de cada una (MediaPipe la da baja si adivina el punto)
  --entrada angulos                 solo los ángulos / desviación de cadera

Arquitectura (perceptrón multicapa):
  NormalizaCuerpo (coordenadas centradas en la cadera, giradas a una orientación fija y divididas
  entre el largo del torso: no dependen del ángulo de la cámara, la distancia ni la estatura)
  → Normalización → Flatten → Dense(256) → Dropout → Dense(128) → Dropout → Dense(64) → Softmax
  con regularización L2 en las capas densas.

Lo que la hace funcionar:
  - Pesos por clase: hay ~2-3 veces más ventanas "incorrecta" que "correcta"; sin compensarlo la
    MLP casi nunca dice "correcta".
  - Aumento de datos en entrenamiento: espejo izquierda↔derecha y ruido en las coordenadas.
  - Early stopping con un 15 % de clips apartados.

Validación cruzada de 5 folds separando por persona (prefijo del archivo); métrica F1 macro. Su fila se agrega a
results/resultados_<target>.csv. Guarda models/<ejercicio>_mlp[_angulos][_errores].keras (+ .json);
en la tabla aparece como mlp_vectores / mlp_angulos.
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
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.utils.class_weight import compute_class_weight

from config import TARGET_FPS, WINDOW_FRAMES
from features import EXERCISES, FEATURES, sequence_names


def update_table(path, row):
    """Agrega (o reemplaza) la fila de este modelo en results/resultados_<target>.csv."""
    tabla = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if not tabla.empty:
        tabla = tabla[~((tabla.ejercicio == row["ejercicio"]) & (tabla.modelo == row["modelo"]))]
    tabla = pd.concat([tabla, pd.DataFrame([row])], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(path, index=False)
    return tabla


def load(npz, exercise, target, entrada):
    d = np.load(npz, allow_pickle=False)
    if f"{exercise}_X" not in d:
        return None
    X = d[f"{exercise}_X"].astype("float32")
    if entrada == "angulos":
        X = X[:, :, :len(FEATURES[exercise])]
    label = d[f"{exercise}_label"].astype(int)
    err = d[f"{exercise}_tipo_error"].astype(str)
    sujeto, video = d[f"{exercise}_sujeto"].astype(str), d[f"{exercise}_video"].astype(str)
    if target == "label":
        y = np.where(label == 1, "correcta", "incorrecta")
    else:
        # la segunda MLP aprende SOLO entre los errores (se usa cuando la primera dijo "mal hecho");
        # los mal hechos sin tipo (carpeta `incorrecta/`, p. ej. Mendeley) no sirven para esto
        keep = (label == 0) & (err != "")
        X, err, sujeto, video = X[keep], err[keep], sujeto[keep], video[keep]
        y = err
    return X, y.astype(str), sujeto, video


def build_model(X_train, n_feats, n_classes, con_vectores, l2=1e-4, dropout=0.3, coords="3d"):
    import keras
    from keras import layers
    from mlp_layers import NormalizaCuerpo

    inp = layers.Input(shape=X_train.shape[1:])
    x = inp
    if con_vectores:
        cuerpo = NormalizaCuerpo(n_feats, orientar=(coords == "3d"))   # en 2D ya viene orientado
        x = cuerpo(x)
        ref = np.asarray(cuerpo(X_train))
    else:
        ref = X_train
    norm = layers.Normalization(axis=-1)
    norm.adapt(ref.reshape(-1, ref.shape[-1]))
    x = layers.Flatten()(norm(x))
    reg = keras.regularizers.l2(l2)
    for units in (256, 128):
        x = layers.Dense(units, activation="relu", kernel_regularizer=reg)(x)
        x = layers.Dropout(dropout)(x)
    x = layers.Dense(64, activation="relu", kernel_regularizer=reg)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    model = keras.Model(inp, out, name="mlp_ejercicios")
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def aumentar(X, y, n_feats, con_vectores, rng, coords="3d"):
    """Original + espejo + ruido (solo si hay coordenadas). No hace falta girar: la capa
    NormalizaCuerpo ya pone el esqueleto en una orientación fija."""
    if not con_vectores:
        return X, y
    from mlp_layers import espejo, ruido
    sigma = 0.01 if coords == "3d" else 0.02   # 3D en metros (torso ≈ 0.5 m); 2D en largos de torso
    Xa = np.concatenate([X, espejo(X, n_feats, negar_x=(coords == "3d")), ruido(X, n_feats, sigma, rng)])
    return Xa, np.concatenate([y, y, y])


def final_de_cada_video(videos, frac=0.15):
    """Índices (entrenar, validar): el último ~15 % de las ventanas de cada video va a validar, dejando una
    ventana de separación (las ventanas se traslapan). Para cuando hay muy pocas personas."""
    tr, va = [], []
    for v in np.unique(videos):
        idx = np.flatnonzero(videos == v)
        n_va = int(round(frac * len(idx)))
        if len(idx) < 5 or n_va == 0:
            tr.extend(idx)
            continue
        tr.extend(idx[:len(idx) - n_va - 1])
        va.extend(idx[len(idx) - n_va:])
    tr, va = np.array(tr, dtype=int), np.array(va, dtype=int)
    return (tr, va) if len(va) else (tr, tr)


def fit(X, y_idx, groups, n_classes, n_feats, con_vectores, epochs, seed=42, videos=None, coords="3d"):
    import keras

    keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    n_grupos = len(np.unique(groups))
    if n_grupos >= 3:
        # aparta personas (o videos) completos para el early stopping: ~15 %, mínimo una
        aparte = max(1, int(round(0.15 * n_grupos)))
        tr, va = next(GroupShuffleSplit(n_splits=1, test_size=aparte, random_state=seed).split(X, y_idx, groups))
    elif videos is not None:
        # 1-2 personas: apartar una persona dejaría muy pocos datos (o clases sin ejemplos);
        # mejor el final de cada video
        tr, va = final_de_cada_video(np.asarray(videos))
    else:
        tr, va = np.arange(len(X)), np.arange(len(X))
    Xtr, ytr = aumentar(X[tr], y_idx[tr], n_feats, con_vectores, rng, coords)
    present = np.unique(ytr)
    w = compute_class_weight("balanced", classes=present, y=ytr)
    model = build_model(Xtr, n_feats, n_classes, con_vectores, coords=coords)
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True)
    hist = model.fit(Xtr, ytr, validation_data=(X[va], y_idx[va]), epochs=epochs, batch_size=64,
                     class_weight=dict(zip(present.tolist(), w)), callbacks=[stop], verbose=0)
    return model, len(hist.history["loss"]), {k: [float(v) for v in vs] for k, vs in hist.history.items()}


def run_exercise(args, exercise):
    data = load(args.npz, exercise, args.target, args.entrada)
    if data is None:
        print(f"\n### {exercise}: no hay secuencias en {args.npz}, se omite")
        return
    X, y, groups, videos = data
    with np.load(args.npz, allow_pickle=False) as d:
        coords = str(d["coords"]) if "coords" in d.files else "3d"   # npz viejos eran 3D
    print(f"\n(puntos {coords})")
    classes = sorted(np.unique(y))
    if len(classes) < 2:
        print(f"\n### {exercise}: solo hay una clase, se omite")
        return
    y_idx = np.array([classes.index(c) for c in y])
    n_feats = len(FEATURES[exercise])
    con_vectores = args.entrada == "vectores"
    key = "mlp_vectores" if con_vectores else "mlp_angulos"   # clave en la tabla de resultados
    archivo = "mlp" if con_vectores else "mlp_angulos"       # models/<ejercicio>_<archivo>.keras
    nombre = "MLP (vectores MediaPipe)" if con_vectores else "MLP (solo ángulos)"
    print(f"\n### {exercise} — {nombre} | {len(X)} ventanas de {len(np.unique(videos))} videos | "
          f"entrada {X.shape[1]} cuadros x {X.shape[2]} valores")
    print("    clases:", ", ".join(f"{c}={int((y == c).sum())}" for c in classes))

    t0 = time.time()
    n_grupos = len(np.unique(groups))
    if n_grupos < 2:
        print("    Solo hay una persona: hace falta grabar a más gente para validar por persona.")
        return
    por = "persona" if n_grupos < 0.5 * len(np.unique(videos)) else "video"
    print(f"    validación cruzada separando por {por} ({n_grupos} {por}s distint{"a" if por == "persona" else "o"}s)")
    splits = list(GroupKFold(n_splits=min(args.folds, n_grupos)).split(X, y_idx, groups))
    pred = np.empty(len(X), dtype=object)
    f1_folds = []
    for k, (tr, te) in enumerate(splits, 1):
        model, ep, _ = fit(X[tr], y_idx[tr], groups[tr], len(classes), n_feats, con_vectores, args.epochs,
                        videos=videos[tr], coords=coords)
        pred[te] = np.array(classes)[model.predict(X[te], verbose=0).argmax(1)]
        f1_folds.append(f1_score(y[te], pred[te].astype(str), average="macro", labels=classes, zero_division=0))
        quien = ", ".join(sorted(np.unique(groups[te])))
        print(f"    fold {k}/{len(splits)} (prueba: {quien}): {ep} épocas, "
              f"acc={np.mean(pred[te] == y[te]):.3f}  F1={f1_folds[-1]:.3f}")
    pred = pred.astype(str)
    secs = time.time() - t0
    row = dict(ejercicio=exercise, target=args.target, modelo=key, nombre=nombre,
               f1_macro=f1_score(y, pred, average="macro"), balanced_acc=balanced_accuracy_score(y, pred),
               accuracy=accuracy_score(y, pred), segundos=secs,
               f1_media_folds=float(np.mean(f1_folds)), f1_std_folds=float(np.std(f1_folds)),
               f1_folds=";".join(f"{f:.4f}" for f in f1_folds), n_personas=n_grupos, n_videos=len(np.unique(videos)))
    print(f"    F1 por fold: media {row['f1_media_folds']:.3f} ± {row['f1_std_folds']:.3f}")
    print(f"    {nombre:26s} F1={row['f1_macro']:.3f}  bal_acc={row['balanced_acc']:.3f}  "
          f"acc={row['accuracy']:.3f}  ({secs:.0f}s)")

    out_res = Path(args.out_results)
    out_res.mkdir(parents=True, exist_ok=True)
    reporte = (f"{exercise} | target={args.target} | {nombre}\nValidación cruzada separando por {por} "
               f"({len(splits)} folds)\n\n"
               + classification_report(y, pred, labels=classes, zero_division=0)
               + "\nMatriz de confusión (filas = real, columnas = predicho)\n"
               + pd.DataFrame(confusion_matrix(y, pred, labels=classes), index=classes,
                              columns=classes).to_string() + "\n")
    (out_res / f"{exercise}_{args.target}_{key}_reporte.txt").write_text(reporte, encoding="utf-8")
    pd.DataFrame(confusion_matrix(y, pred, labels=classes), index=classes, columns=classes).to_csv(
        out_res / f"{exercise}_{args.target}_{key}_confusion.csv")
    por_clase = classification_report(y, pred, labels=classes, zero_division=0, output_dict=True)
    pd.DataFrame({c: por_clase[c] for c in classes}).T.to_csv(out_res / f"{exercise}_{args.target}_{key}_por_clase.csv")
    update_table(out_res / f"resultados_{args.target}.csv", row)

    model, ep, historia = fit(X, y_idx, groups, len(classes), n_feats, con_vectores, args.epochs, videos=videos,
                              coords=coords)
    historia["epoca_final"] = ep
    (out_res / f"{exercise}_{args.target}_{key}_historia.json").write_text(json.dumps(historia), encoding="utf-8")
    out_m = Path(args.out_models)
    out_m.mkdir(parents=True, exist_ok=True)
    base = out_m / f"{exercise}_{archivo}{'' if args.target == 'label' else '_errores'}"
    model.save(base.with_suffix(".keras"))
    meta = dict(exercise=exercise, target=args.target, classes=classes, model_name=nombre,
                entrada=args.entrada, coords=coords, f1_macro=row["f1_macro"], window=WINDOW_FRAMES, fps=TARGET_FPS,
                inputs=sequence_names(exercise)[:X.shape[2]])
    base.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"    guardado: {base.with_suffix('.keras')} ({ep} épocas)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="data/processed/secuencias.npz")
    ap.add_argument("--exercise", choices=EXERCISES, default=None, help="por defecto, todos")
    ap.add_argument("--target", choices=["label", "tipo_error"], default="label")
    ap.add_argument("--entrada", choices=["vectores", "angulos"], default="vectores")
    ap.add_argument("--epochs", type=int, default=80)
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
