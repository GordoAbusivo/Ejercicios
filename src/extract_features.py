"""Recorre data/raw, extrae poses con MediaPipe y guarda data/processed/features.csv.

Estructura esperada:
  data/raw/<ejercicio>/<correcta | incorrecta_<tipo_error>>/<persona>_<n>.mp4
  ej: data/raw/lagartija/incorrecta_cadera_caida/ana_003.mp4

El prefijo antes del primer "_" del nombre del archivo se usa como "sujeto", para
separar personas entre entrenamiento y prueba (evita que el modelo memorice a alguien).
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from config import MIN_FRAMES, MIN_VISIBILITY, STRIDE_FRAMES, TARGET_FPS, WINDOW_FRAMES
from features import EXERCISES, aggregate, frame_features
from pose_utils import PoseExtractor

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv"}


def video_sequence(path, extractor, exercise):
    extractor.new_video()  # reinicia el seguimiento: cada video empieza desde cero
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, round(fps / TARGET_FPS))
    seq, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            lm = extractor.process(frame)
            if lm is not None:
                f, vis = frame_features(lm, exercise)
                if vis >= MIN_VISIBILITY:
                    seq.append(list(f.values()))
        i += 1
    cap.release()
    return np.array(seq)


def windows(seq):
    if len(seq) < MIN_FRAMES:
        return []
    if len(seq) < WINDOW_FRAMES:
        return [seq]
    return [seq[s:s + WINDOW_FRAMES] for s in range(0, len(seq) - WINDOW_FRAMES + 1, STRIDE_FRAMES)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed/features.csv")
    args = ap.parse_args()

    extractor = PoseExtractor()
    rows = []
    for ex in EXERCISES:
        for label_dir in sorted((Path(args.raw) / ex).glob("*")):
            if not label_dir.is_dir():
                continue
            name = label_dir.name
            label = 1 if name == "correcta" else 0
            error = "" if label == 1 else name.replace("incorrecta_", "", 1)
            for vid in sorted(label_dir.iterdir()):
                if vid.suffix.lower() not in VIDEO_EXT:
                    continue
                seq = video_sequence(vid, extractor, ex)
                wins = windows(seq)
                print(f"{ex}/{name}/{vid.name}: {len(seq)} cuadros → {len(wins)} ventanas")
                for k, w in enumerate(wins):
                    row = dict(ejercicio=ex, label=label, tipo_error=error,
                               sujeto=vid.stem.split("_")[0], video=vid.name, ventana=k)
                    row.update(aggregate(w, ex))
                    rows.append(row)
    extractor.close()

    if not rows:
        print("No se encontraron videos. Revisa la estructura de data/raw (ver README).")
        return
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nGuardado: {out} ({len(rows)} ventanas)")


if __name__ == "__main__":
    main()
