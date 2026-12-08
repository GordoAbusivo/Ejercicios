"""Demo en vivo con la cámara (o sobre un video): MediaPipe heavy → vectores → MLP.

  python src/predict_realtime.py                                       # webcam (empieza en lagartija)
  python src/predict_realtime.py --exercise plancha --camara 1         # otra cámara
  python src/predict_realtime.py --exercise sentadilla --source video.mp4
  python src/predict_realtime.py --exercise lagartija --save demo.mp4  # además graba la demo
  python src/predict_realtime.py --exercise plancha --source clip.mp4 --save out.mp4 --no-window  # Colab

Usa models/<ejercicio>_mlp.keras (bien / mal hecho) y, si existe, models/<ejercicio>_mlp_errores.keras
(qué error es). Los dos los crea train_mlp.py.

Teclas en la ventana:  1 lagartija · 2 sentadilla · 3 plancha · c cambiar de cámara · m espejo ·
r reiniciar el contador · q salir.
Para la cámara dentro de Google Colab ver colab_webcam.py.
"""
import argparse
import json
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from config import MIN_VISIBILITY, TARGET_FPS, WINDOW_FRAMES
from features import EXERCISES, frame_features, frame_vector, puntos
from interfaz import BLANCO, NARANJA, NOMBRES, ROJO, VERDE, Repeticiones, ayuda, barra, panel, texto_error
from pose_utils import PoseExtractor

SUAVIZADO = 5   # promedia las últimas N predicciones para que no parpadee
VENTANA_S = (WINDOW_FRAMES - 1) / TARGET_FPS   # la ventana siempre cubre ~2 s REALES
MAX_HUECO_S = 1.0                              # si pasa más tiempo sin cuerpo visible, se empieza de nuevo
FPS_MINIMO = 6                                 # debajo de esto el resultado es poco confiable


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


def ventana_por_tiempo(tiempos, vectores, t_fin):
    """Remuestrea los vectores a TARGET_FPS en los últimos VENTANA_S segundos (interpolación lineal).

    La MLP se entrenó con ventanas de 30 cuadros a 15 fps (2 s). Si la cámara va más lenta (Colab: 2-5 fps)
    o más rápida, juntar "30 cuadros" cubriría otro tiempo y el movimiento se vería distinto; así la ventana
    siempre son los últimos 2 s reales."""
    tiempos = np.asarray(tiempos, dtype=float)
    V = np.asarray(vectores, dtype="float32")
    objetivo = t_fin - np.arange(WINDOW_FRAMES - 1, -1, -1) / TARGET_FPS
    return np.stack([np.interp(objetivo, tiempos, V[:, j]) for j in range(V.shape[1])], axis=1).astype("float32")


def mejor_modelo(exercise, errores=False, carpeta="models"):
    """De los modelos entrenados de un ejercicio (vectores completos o solo ángulos), el de mayor F1 en la
    validación por persona (guardado en su .json). Si solo hay uno, ese."""
    suf = "_errores" if errores else ""
    candidatos = [Path(carpeta) / f"{exercise}_mlp{suf}.keras", Path(carpeta) / f"{exercise}_mlp_angulos{suf}.keras"]
    mejor, f1_mejor = None, -1.0
    for c in candidatos:
        if c.exists() and c.with_suffix(".json").exists():
            f1 = json.loads(c.with_suffix(".json").read_text(encoding="utf-8")).get("f1_macro", 0.0)
            if f1 > f1_mejor:
                mejor, f1_mejor = c, f1
    return str(mejor) if mejor else str(candidatos[0])


class Demo:
    """Procesa cuadro por cuadro: MediaPipe → vector de la persona → MLP → dibuja el resultado.

    La ventana que ve la MLP son siempre los últimos 2 s reales, remuestreados a 15 fps, vaya la cámara
    a la velocidad que vaya. `process(frame, t)`: t en segundos (para un video, índice / fps); si no se
    da, se usa el reloj. `step` ya no se usa (se deja por compatibilidad)."""

    def __init__(self, exercise, model=None, errores=None, step=1):
        self.ext = PoseExtractor()
        self.hist = deque()                 # (t, vector) de los cuadros con el cuerpo completo
        self.probs, self.err_txt, self.i = deque(maxlen=SUAVIZADO), None, 0
        self.t_prev, self.dts = None, deque(maxlen=15)
        self.ayuda = ""                     # texto de teclas abajo (lo pone main)
        self.cambiar_ejercicio(exercise, model, errores)

    def cambiar_ejercicio(self, exercise, model=None, errores=None):
        """Carga las MLP de otro ejercicio y reinicia ventana y contador."""
        self.exercise = exercise
        # si no se pide uno en particular, el que mejor salió en la validación por persona
        self.mlp = load_mlp(model or mejor_modelo(exercise))
        self.errores = load_mlp(errores or mejor_modelo(exercise, errores=True))
        self.reps = Repeticiones(exercise)
        self._reset()

    @property
    def model_name(self):
        if not self.mlp:
            return "ninguno (falta models/<ejercicio>_mlp.keras)"
        txt = self.mlp["model_name"]
        if self.errores:
            txt += f" | errores: {self.errores['model_name']}"
        return txt

    def _reset(self):
        self.hist.clear(); self.probs.clear(); self.err_txt = None

    @property
    def fps(self):
        return 1.0 / np.mean(self.dts) if self.dts else 0.0

    def process(self, frame, t=None):
        """Dibuja sobre `frame` (BGR) y lo devuelve."""
        t = time.monotonic() if t is None else float(t)
        if self.t_prev is not None and t > self.t_prev:
            self.dts.append(t - self.t_prev)
        self.t_prev = t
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
                nuevo = None
                if self.hist and t - self.hist[-1][0] > MAX_HUECO_S:
                    self._reset()
                self.hist.append((t, frame_vector(lm, f, self.exercise)))
                while len(self.hist) > 2 and self.hist[1][0] <= t - VENTANA_S:
                    self.hist.popleft()              # se queda uno antes del inicio, para interpolar
                if t - self.hist[0][0] >= VENTANA_S - 1e-6:
                    ts, vs = zip(*self.hist)
                    ventana = ventana_por_tiempo(ts, vs, t)
                    if self.mlp:
                        cls, pr = predict_proba(self.mlp, ventana)
                        self.probs.append(float(pr[cls.index("correcta")]))
                        nuevo = float(np.mean(self.probs))
                    if self.errores:
                        cls, pr = predict_proba(self.errores, ventana)
                        self.err_txt = str(cls[int(np.argmax(pr))])
                self.reps.update(t, f, nuevo, self.err_txt if (nuevo is not None and nuevo < 0.5) else None)
            else:
                msg = "Muestra el cuerpo completo"
                self._reset()
            self.ext.draw(frame)
        self.i += 1

        lineas = [(NOMBRES.get(self.exercise, self.exercise).upper(), BLANCO, 0.75)]
        p = None
        if self.probs:
            p = float(np.mean(self.probs))
            ok_form = p >= 0.5
            lineas.append((f"{'BIEN HECHO' if ok_form else 'MAL HECHO'}  {p:.0%}", VERDE if ok_form else ROJO, 1.0))
            if not ok_form:
                consejo = texto_error(self.exercise, self.err_txt)
                if consejo:
                    lineas.append((consejo, ROJO, 0.7))
        elif not self.mlp:
            lineas.append(("Sin modelo: copia la carpeta models/ del Drive", NARANJA, 0.65))
        elif msg is None:
            junto = (t - self.hist[0][0]) if self.hist else 0.0
            lineas.append((f"Analizando... {junto:.1f}/{VENTANA_S:.0f} s", BLANCO, 0.7))
        if msg:
            lineas.append((msg, NARANJA, 0.7))
        lineas += [(txt, color, 0.65) for txt, color in self.reps.lineas()]
        if len(self.dts) >= 5 and self.fps < FPS_MINIMO:
            lineas.append((f"Camara lenta ({self.fps:.1f} fps): resultado poco confiable", NARANJA, 0.55))
        panel(frame, lineas)
        if p is not None:
            barra(frame, p, frame.shape[1] - 240, 14)       # barra bien (verde) / mal (rojo), arriba a la derecha
        txt = f"{self.fps:4.1f} fps"
        ayuda(frame, f"{txt} | {self.ayuda}" if self.ayuda else txt)
        return frame

    def close(self):
        self.ext.close()


def abrir_camara(i):
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") and __import__("os").name == "nt" \
        else cv2.VideoCapture(i)
    if not cap.isOpened() or not cap.read()[0]:
        cap.release()
        return None
    return cap


def siguiente_camara(actual, maximo=6):
    """Busca la siguiente cámara que funcione después de `actual` (da la vuelta)."""
    for k in range(1, maximo + 1):
        i = (actual + k) % maximo
        cap = abrir_camara(i)
        if cap is not None:
            return i, cap
    return None, None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exercise", default="lagartija", choices=EXERCISES)
    ap.add_argument("--camara", type=int, default=0, help="número de cámara (0, 1, 2...)")
    ap.add_argument("--source", default=None, help="ruta de un video en lugar de la cámara")
    ap.add_argument("--model", default=None, help="por defecto models/<ejercicio>_mlp.keras")
    ap.add_argument("--errores", default=None, help="por defecto models/<ejercicio>_mlp_errores.keras")
    ap.add_argument("--save", default=None, help="guardar el video de la demo (mp4)")
    ap.add_argument("--no-window", action="store_true", help="no abrir ventana (Colab / servidor)")
    ap.add_argument("--sin-espejo", action="store_true", help="no voltear la imagen de la cámara")
    args = ap.parse_args()

    if args.source and args.source.isdigit():          # compatibilidad: --source 1 = cámara 1
        args.camara, args.source = int(args.source), None
    es_archivo = args.source is not None
    if es_archivo:
        cap = cv2.VideoCapture(args.source)
    else:
        cap = abrir_camara(args.camara)
        if cap is None:
            i, cap = siguiente_camara(args.camara)
            if cap is None:
                raise SystemExit("No se pudo abrir ninguna cámara (¿la usa otra app?, ¿tiene tapa?).")
            print(f"La cámara {args.camara} no abrió; uso la {i}.")
            args.camara = i
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    demo = Demo(args.exercise, args.model, args.errores)
    espejo = not es_archivo and not args.sin_espejo
    if not args.no_window and not es_archivo:
        demo.ayuda = "1 lagartija  2 sentadilla  3 plancha  c camara  m espejo  r reiniciar  q salir"
        cv2.namedWindow("Deteccion de ejercicios (MLP)", cv2.WINDOW_NORMAL)
    print("Modelo:", demo.model_name)
    writer, n = None, 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if espejo:
            frame = cv2.flip(frame, 1)
        # video: el tiempo sale del número de cuadro; cámara: del reloj
        frame = demo.process(frame, n / fps if es_archivo else None)
        n += 1
        if args.save:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            writer.write(frame)
        if not args.no_window:
            cv2.imshow("Deteccion de ejercicios (MLP)", frame)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q") or k == 27:
                break
            elif k in (ord("1"), ord("2"), ord("3")):
                ej = {ord("1"): "lagartija", ord("2"): "sentadilla", ord("3"): "plancha"}[k]
                demo.cambiar_ejercicio(ej)
                print("Ejercicio:", ej, "| modelo:", demo.model_name)
            elif k == ord("r"):
                demo.reps.reset()
            elif k == ord("m"):
                espejo = not espejo
            elif k == ord("c") and not es_archivo:
                i, nueva = siguiente_camara(args.camara)
                if nueva is not None and i != args.camara:
                    cap.release()
                    cap, args.camara = nueva, i
                    demo._reset()
                    print("Cámara", i)
                elif nueva is not None:
                    nueva.release()
                    print("No hay otra cámara disponible")

    cap.release()
    if writer:
        writer.release()
        print("Demo guardada en", args.save)
    demo.close()
    if not args.no_window:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
