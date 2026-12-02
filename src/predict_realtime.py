"""Demo en vivo (webcam) o sobre un video.

  python src/predict_realtime.py --exercise plancha                    # webcam, usa models/plancha_mejor.joblib
  python src/predict_realtime.py --exercise sentadilla --source video.mp4
  python src/predict_realtime.py --exercise plancha --errores models/plancha_errores.joblib
  python src/predict_realtime.py --exercise lagartija --save demo.mp4  # graba la demo
  python src/predict_realtime.py --exercise plancha --model models/plancha_cnn.keras   # la CNN
  python src/predict_realtime.py --exercise plancha --model ninguno     # solo reglas
  python src/predict_realtime.py --exercise plancha --source clip.mp4 --save out.mp4 --no-window  # Colab

Si no se da --model, usa models/<ejercicio>_mejor.joblib (lo crea compare_models.py) cuando existe.
Con --errores también muestra QUÉ error detecta el modelo. Salir: tecla q.
"""
import argparse
import json
from collections import deque
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd

from config import MIN_VISIBILITY, TARGET_FPS, WINDOW_FRAMES
from exercises import check_rules
from features import EXERCISES, aggregate, frame_features, frame_vector
from pose_utils import PoseExtractor

SUAVIZADO = 5   # promedia las últimas N predicciones para que no parpadee


def load_bundle(path):
    """Carga un modelo clásico (.joblib) o una CNN (.keras + su .json)."""
    if not path or str(path).lower() == "ninguno" or not Path(path).exists():
        return None
    path = Path(path)
    if path.suffix == ".keras":
        import tensorflow as tf
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        return {"kind": "cnn", "model": tf.keras.models.load_model(path), "classes": meta["classes"],
                "n_inputs": len(meta["inputs"]), "model_name": meta.get("model_name", "CNN")}
    b = joblib.load(path)
    b["kind"] = "clasico"
    return b


def predict_proba(bundle, feats, seq):
    """Probabilidades por clase. feats = resumen de la ventana; seq = ventana cuadro por cuadro."""
    if bundle["kind"] == "cnn":
        x = np.asarray(seq, dtype="float32")[None, :, :bundle["n_inputs"]]
        return bundle["classes"], bundle["model"](x, training=False).numpy()[0]
    row = pd.DataFrame([feats])[bundle["columns"]]
    return list(bundle["model"].classes_), bundle["model"].predict_proba(row)[0]


def prob_correcta(bundle, row):
    """Probabilidad de forma correcta. Sirve con modelos de compare_models.py (clases
    'correcta'/'incorrecta') y con los de train.py (clases 1/0)."""
    proba = bundle["model"].predict_proba(row)[0]
    classes = list(bundle["model"].classes_)
    key = "correcta" if "correcta" in classes else 1
    return float(proba[classes.index(key)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exercise", required=True, choices=EXERCISES)
    ap.add_argument("--source", default="0", help="0 = webcam, o ruta de un video")
    ap.add_argument("--model", default=None, help="por defecto models/<ejercicio>_mejor.joblib")
    ap.add_argument("--errores", default=None, help="modelo de tipo de error (opcional)")
    ap.add_argument("--save", default=None, help="guardar el video de la demo (mp4)")
    ap.add_argument("--no-window", action="store_true", help="no abrir ventana (Colab / servidor)")
    args = ap.parse_args()

    bundle = load_bundle(args.model or f"models/{args.exercise}_mejor.joblib")
    errores = load_bundle(args.errores)
    print("Modelo:", bundle.get("model_name", args.model) if bundle else "ninguno (solo reglas)")

    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, round(fps / TARGET_FPS))
    writer = None
    ext = PoseExtractor()
    buf, vbuf, i = deque(maxlen=WINDOW_FRAMES), deque(maxlen=WINDOW_FRAMES), 0
    probs, err_txt = deque(maxlen=SUAVIZADO), None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        msgs = []
        lm = ext.process(frame)
        if lm is not None:
            f, vis = frame_features(lm, args.exercise)
            if vis >= MIN_VISIBILITY:
                msgs = check_rules(args.exercise, f)
                if i % step == 0:
                    buf.append(list(f.values()))
                    vbuf.append(frame_vector(lm, f, args.exercise))
                    if len(buf) == WINDOW_FRAMES and (bundle or errores):
                        feats = aggregate(buf, args.exercise)
                        if bundle:
                            cls, pr = predict_proba(bundle, feats, vbuf)
                            probs.append(float(pr[cls.index("correcta" if "correcta" in cls else 1)]))
                        if errores:
                            cls, pr = predict_proba(errores, feats, vbuf)
                            err_txt = str(cls[int(np.argmax(pr))])
            else:
                msgs = ["Muestra el cuerpo completo"]
                buf.clear(); vbuf.clear(); probs.clear(); err_txt = None
            ext.draw(frame)
        i += 1

        y = 30
        if probs:
            p = float(np.mean(probs))
            ok_form = p >= 0.5
            color = (0, 200, 0) if ok_form else (0, 0, 255)
            cv2.putText(frame, f"{'CORRECTA' if ok_form else 'INCORRECTA'} ({p:.0%})", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            y += 35
        if err_txt and err_txt != "correcta":
            cv2.putText(frame, f"Modelo: {err_txt.replace('_', ' ')}", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            y += 30
        for m in msgs:
            cv2.putText(frame, m, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
            y += 30

        if args.save:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            writer.write(frame)
        if not args.no_window:
            cv2.imshow("Deteccion de ejercicios", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if writer:
        writer.release()
        print("Demo guardada en", args.save)
    ext.close()
    if not args.no_window:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
