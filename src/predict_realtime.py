"""Demo en vivo con la cámara (o sobre un video): MediaPipe heavy → vectores → MLP.

  python src/predict_realtime.py --exercise plancha                    # webcam
  python src/predict_realtime.py --exercise sentadilla --source video.mp4
  python src/predict_realtime.py --exercise lagartija --save demo.mp4  # además graba la demo
  python src/predict_realtime.py --exercise plancha --source clip.mp4 --save out.mp4 --no-window  # Colab

Usa models/<ejercicio>_mlp.keras (bien / mal hecho) y, si existe, models/<ejercicio>_mlp_errores.keras
(qué error es). Los dos los crea train_mlp.py. Salir: tecla q.
Para la cámara dentro de Google Colab ver colab_webcam.py.
"""
import argparse
import json
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from config import MIN_VISIBILITY, TARGET_FPS, WINDOW_FRAMES
from features import EXERCISES, frame_features, frame_vector, puntos
from pose_utils import PoseExtractor

SUAVIZADO = 5   # promedia las últimas N predicciones para que no parpadee


def load_mlp(path):
    """Carga una MLP de train_mlp.py (.keras + su .json). None si no existe."""
    if not path or not Path(path).exists():
        return None
    import keras
    import mlp_layers  # noqa: F401  (registra la capa NormalizaCuerpo)
    path = Path(path)
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    return {"model": keras.models.load_model(path), "classes": meta["classes"],
            "n_inputs": len(meta["inputs"]), "model_name": meta.get("model_name", "MLP"),
            "coords": meta.get("coords", "3d")}


def predict_proba(mlp, ventana):
    """(clases, probabilidades) para una ventana de WINDOW_FRAMES vectores."""
    x = np.asarray(ventana, dtype="float32")[None, :, :mlp["n_inputs"]]
    return mlp["classes"], mlp["model"](x, training=False).numpy()[0]


class Demo:
    """Procesa cuadro por cuadro: MediaPipe → vector de la persona → MLP → dibuja el resultado.

    step: cada cuántos cuadros se agrega uno a la ventana (para imitar TARGET_FPS)."""

    def __init__(self, exercise, model=None, errores=None, step=1):
        self.exercise, self.step = exercise, max(1, int(step))
        self.mlp = load_mlp(model or f"models/{exercise}_mlp.keras")
        self.errores = load_mlp(errores or f"models/{exercise}_mlp_errores.keras")
        self.ext = PoseExtractor()
        self.buf = deque(maxlen=WINDOW_FRAMES)
        self.probs, self.err_txt, self.i = deque(maxlen=SUAVIZADO), None, 0

    @property
    def model_name(self):
        return self.mlp["model_name"] if self.mlp else "ninguno (falta models/<ejercicio>_mlp.keras)"

    def _reset(self):
        self.buf.clear(); self.probs.clear(); self.err_txt = None

    def process(self, frame):
        """Dibuja sobre `frame` (BGR) y lo devuelve."""
        msg = None
        lm = self.ext.process(frame)
        if lm is None:
            msg = "No se detecta a nadie"
            self._reset()
        else:
            # los mismos puntos (2D o 3D) con los que se entrenó el modelo
            lm = puntos(self.ext, lm, self.mlp["coords"] if self.mlp else None)
            f, vis = frame_features(lm, self.exercise)
            if vis >= MIN_VISIBILITY:
                if self.i % self.step == 0:
                    self.buf.append(frame_vector(lm, f, self.exercise))
                    if len(self.buf) == WINDOW_FRAMES:
                        if self.mlp:
                            cls, pr = predict_proba(self.mlp, self.buf)
                            self.probs.append(float(pr[cls.index("correcta")]))
                        if self.errores:
                            cls, pr = predict_proba(self.errores, self.buf)
                            self.err_txt = str(cls[int(np.argmax(pr))])
            else:
                msg = "Muestra el cuerpo completo"
                self._reset()
            self.ext.draw(frame)
        self.i += 1

        y = 30
        if self.probs:
            p = float(np.mean(self.probs))
            ok_form = p >= 0.5
            color = (0, 200, 0) if ok_form else (0, 0, 255)
            cv2.putText(frame, f"{'BIEN HECHO' if ok_form else 'MAL HECHO'} ({p:.0%})", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            y += 35
            if not ok_form and self.err_txt and self.err_txt != "correcta":
                cv2.putText(frame, self.err_txt.replace("_", " "), (10, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                y += 30
        elif self.mlp and msg is None:
            cv2.putText(frame, f"Analizando... {len(self.buf)}/{WINDOW_FRAMES}", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            y += 30
        if msg:
            cv2.putText(frame, msg, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
        return frame

    def close(self):
        self.ext.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exercise", required=True, choices=EXERCISES)
    ap.add_argument("--source", default="0", help="0 = webcam, o ruta de un video")
    ap.add_argument("--model", default=None, help="por defecto models/<ejercicio>_mlp.keras")
    ap.add_argument("--errores", default=None, help="por defecto models/<ejercicio>_mlp_errores.keras")
    ap.add_argument("--save", default=None, help="guardar el video de la demo (mp4)")
    ap.add_argument("--no-window", action="store_true", help="no abrir ventana (Colab / servidor)")
    args = ap.parse_args()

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
            cv2.imshow("Deteccion de ejercicios (MLP)", frame)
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
