"""Demo en vivo (webcam) o sobre un video.

  python src/predict_realtime.py --exercise lagartija --source 0
  python src/predict_realtime.py --exercise plancha --source mi_video.mp4 --model models/plancha_rf.joblib

Sin --model solo muestra las reglas geométricas. Con modelo muestra además la
probabilidad de forma correcta. Salir: tecla q.
"""
import argparse
from collections import deque
from pathlib import Path

import cv2
import joblib
import pandas as pd

from config import MIN_VISIBILITY, TARGET_FPS, WINDOW_FRAMES
from exercises import check_rules
from features import EXERCISES, aggregate, frame_features
from pose_utils import PoseExtractor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exercise", required=True, choices=EXERCISES)
    ap.add_argument("--source", default="0")
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    bundle = joblib.load(args.model) if args.model and Path(args.model).exists() else None
    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, round(fps / TARGET_FPS))
    ext = PoseExtractor()
    buf, i, prob = deque(maxlen=WINDOW_FRAMES), 0, None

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
                    if bundle and len(buf) == WINDOW_FRAMES:
                        row = pd.DataFrame([aggregate(buf, args.exercise)])[bundle["columns"]]
                        prob = float(bundle["model"].predict_proba(row)[0][1])
            else:
                msgs = ["Muestra el cuerpo completo"]
            ext.draw(frame)
        i += 1

        y = 30
        if prob is not None:
            ok_form = prob >= 0.5
            color = (0, 200, 0) if ok_form else (0, 0, 255)
            txt = f"{'CORRECTA' if ok_form else 'INCORRECTA'} ({prob:.0%})"
            cv2.putText(frame, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            y += 35
        for m in msgs:
            cv2.putText(frame, m, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
            y += 30
        cv2.imshow("Deteccion de ejercicios", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    ext.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
