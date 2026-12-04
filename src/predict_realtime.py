"""Demo en vivo (webcam) o sobre un video.

  python src/predict_realtime.py --exercise plancha                    # webcam, usa models/plancha_mejor.joblib
  python src/predict_realtime.py --exercise sentadilla --source video.mp4
  python src/predict_realtime.py --exercise plancha --errores models/plancha_errores.joblib
  python src/predict_realtime.py --exercise plancha --model models/plancha_cnn.keras   # la CNN
  python src/predict_realtime.py --exercise plancha --model auto       # el de mejor F1 (results/comparacion_*.csv)
  python src/predict_realtime.py --exercise lagartija --save demo.mp4  # graba la demo
  python src/predict_realtime.py --exercise plancha --model ninguno     # solo reglas
  python src/predict_realtime.py --exercise plancha --source clip.mp4 --save out.mp4 --no-window  # Colab

Si no se da --model, usa models/<ejercicio>_mejor.joblib (lo crea compare_models.py) cuando existe.
Con --errores también muestra QUÉ error detecta el modelo. Salir: tecla q.
Para la webcam dentro de Google Colab ver colab_webcam.py.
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
        import mlp_layers  # noqa: F401  (registra la capa NormalizaCuerpo de la MLP)
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        return {"kind": "cnn", "model": tf.keras.models.load_model(path), "classes": meta["classes"],
                "n_inputs": len(meta["inputs"]), "model_name": meta.get("model_name", "red Keras")}
    b = joblib.load(path)
    b["kind"] = "clasico"
    return b


def _class_names(bundle):
    """Nombres de las clases en el orden de predict_proba. Los modelos de compare_models.py se
    entrenan con números y guardan los nombres en bundle['classes']; los de train.py usan 0/1."""
    raw = list(bundle["model"].classes_)
    names = bundle.get("classes")
    if names and len(names) == len(raw) and all(isinstance(c, (int, np.integer)) for c in raw):
        return [names[int(c)] for c in raw]
    return raw


def predict_proba(bundle, feats, seq):
    """(clases, probabilidades). feats = resumen de la ventana; seq = ventana cuadro por cuadro."""
    if bundle["kind"] == "cnn":
        x = np.asarray(seq, dtype="float32")[None, :, :bundle["n_inputs"]]
        return bundle["classes"], bundle["model"](x, training=False).numpy()[0]
    row = pd.DataFrame([feats])[bundle["columns"]]
    return _class_names(bundle), bundle["model"].predict_proba(row)[0]


def prob_correcta(bundle, row):
    """Probabilidad de forma correcta para un modelo clásico y una fila de features."""
    proba = bundle["model"].predict_proba(row)[0]
    classes = _class_names(bundle)
    key = "correcta" if "correcta" in classes else 1
    return float(proba[classes.index(key)])


class Demo:
    """Procesa cuadro por cuadro: pose → reglas → modelo → dibuja el resultado sobre el cuadro.

    step: cada cuántos cuadros se agrega uno a la ventana (para imitar TARGET_FPS)."""

    def __init__(self, exercise, model=None, errores=None, step=1):
        self.exercise, self.step = exercise, max(1, int(step))
        self.bundle = load_bundle(model or f"models/{exercise}_mejor.joblib")
        self.errores = load_bundle(errores)
        self.ext = PoseExtractor()
        self.buf, self.vbuf = deque(maxlen=WINDOW_FRAMES), deque(maxlen=WINDOW_FRAMES)
        self.probs, self.err_txt, self.i = deque(maxlen=SUAVIZADO), None, 0

    @property
    def model_name(self):
        if not self.bundle:
            return "ninguno (solo reglas)"
        return self.bundle.get("model_name", "modelo")

    def _reset(self):
        self.buf.clear(); self.vbuf.clear(); self.probs.clear(); self.err_txt = None

    def process(self, frame):
        """Dibuja sobre `frame` (BGR) y lo devuelve."""
        msgs = []
        lm = self.ext.process(frame)
        if lm is None:
            msgs = ["No se detecta a nadie"]
            self._reset()
        else:
            f, vis = frame_features(lm, self.exercise)
            if vis >= MIN_VISIBILITY:
                msgs = check_rules(self.exercise, f)
                if self.i % self.step == 0:
                    self.buf.append(list(f.values()))
                    self.vbuf.append(frame_vector(lm, f, self.exercise))
                    if len(self.buf) == WINDOW_FRAMES and (self.bundle or self.errores):
                        feats = aggregate(self.buf, self.exercise)
                        if self.bundle:
                            cls, pr = predict_proba(self.bundle, feats, self.vbuf)
                            self.probs.append(float(pr[cls.index("correcta" if "correcta" in cls else 1)]))
                        if self.errores:
                            cls, pr = predict_proba(self.errores, feats, self.vbuf)
                            self.err_txt = str(cls[int(np.argmax(pr))])
            else:
                msgs = ["Muestra el cuerpo completo"]
                self._reset()
            self.ext.draw(frame)
        self.i += 1

        y = 30
        if self.probs:
            p = float(np.mean(self.probs))
            ok_form = p >= 0.5
            color = (0, 200, 0) if ok_form else (0, 0, 255)
            cv2.putText(frame, f"{'CORRECTA' if ok_form else 'INCORRECTA'} ({p:.0%})", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            y += 35
        elif self.bundle and lm is not None and msgs[:1] != ["Muestra el cuerpo completo"]:
            cv2.putText(frame, f"Analizando... {len(self.buf)}/{WINDOW_FRAMES}", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            y += 30
        if self.err_txt and self.err_txt != "correcta":
            cv2.putText(frame, f"Modelo: {self.err_txt.replace('_', ' ')}", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            y += 30
        for m in msgs:
            cv2.putText(frame, m, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
            y += 30
        return frame

    def close(self):
        self.ext.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exercise", required=True, choices=EXERCISES)
    ap.add_argument("--source", default="0", help="0 = webcam, o ruta de un video")
    ap.add_argument("--model", default=None,
                    help="ruta, 'auto' (mejor F1 según results/) o nada = models/<ejercicio>_mejor.joblib")
    ap.add_argument("--errores", default=None, help="modelo de tipo de error (opcional)")
    ap.add_argument("--save", default=None, help="guardar el video de la demo (mp4)")
    ap.add_argument("--no-window", action="store_true", help="no abrir ventana (Colab / servidor)")
    args = ap.parse_args()

    if args.model == "auto":
        from elegir_modelo import mejores_modelos
        args.model, auto_err = mejores_modelos(args.exercise)
        args.errores = args.errores or auto_err
        print("Elegidos automáticamente:", args.model, "|", args.errores)

    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    demo = Demo(args.exercise, args.model, args.errores, step=round(fps / TARGET_FPS))
    print("Modelo:", demo.model_name)
    writer = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = demo.process(frame)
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
    demo.close()
    if not args.no_window:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
