"""Recorre data/raw, saca los vectores de la persona con MediaPipe (heavy) y los guarda para la MLP.

Estructura esperada:
  data/raw/<ejercicio>/<correcta | incorrecta_<tipo_error>>/<persona>_<n>.mp4
  ej: data/raw/lagartija/incorrecta_cadera_caida/ana_003.mp4

Las carpetas de ejercicio pueden venir como en el Drive ("Lagartijas", "Sentadillas",
"Plancha"): se aceptan mayúsculas y plural. Las carpetas de clase que no se llamen
`correcta` ni empiecen con `incorrecta_` se IGNORAN con un aviso (p. ej. una carpeta
personal con videos sin clasificar).

El prefijo antes del primer "_" del nombre del archivo se usa como "sujeto", para
separar personas entre entrenamiento y prueba (evita que el modelo memorice a alguien).

  python src/extract_features.py                         # todo
  python src/extract_features.py --exercise plancha      # solo un ejercicio
  python src/extract_features.py --workers 4             # 4 procesos en paralelo
  python src/extract_features.py --checkpoint ckpt/      # guarda cada video; si se corta, continúa

Salidas:
  data/processed/secuencias.npz   ventanas de 30 cuadros (2 s) con el vector de la persona en cada
                                  cuadro: la entrada de la MLP (train_mlp.py)
  data/processed/muestras.csv     una fila por ventana (ejercicio, clase, video): para contar muestras
"""
import argparse
import os
import pickle
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from config import MIN_FRAMES, MIN_VISIBILITY, STRIDE_FRAMES, TARGET_FPS, WINDOW_FRAMES
from features import EXERCISES, frame_features, frame_vector, pad_window, puntos
import pose_utils

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv"}


def exercise_of(dirname):
    """'Lagartijas' -> 'lagartija', 'Plancha' -> 'plancha'; None si no es un ejercicio."""
    n = dirname.strip().lower()
    for ex in EXERCISES:
        if n in (ex, ex + "s"):
            return ex
    return None


def label_of(dirname):
    """'correcta' -> (1, ''); 'incorrecta_cadera_alta' -> (0, 'cadera_alta'); otra -> None."""
    n = dirname.strip().lower()
    if n == "correcta":
        return 1, ""
    if n.startswith("incorrecta"):
        return 0, n.replace("incorrecta", "", 1).lstrip("_")
    return None


def find_videos(raw, only=None):
    """Lista de (ejercicio, label, tipo_error, ruta) y lista de avisos."""
    jobs, avisos = [], []
    for ex_dir in sorted(Path(raw).iterdir()) if Path(raw).exists() else []:
        if not ex_dir.is_dir():
            continue
        ex = exercise_of(ex_dir.name)
        if ex is None:
            avisos.append(f"Carpeta ignorada (no es un ejercicio): {ex_dir}")
            continue
        if only and ex != only:
            continue
        for label_dir in sorted(ex_dir.iterdir()):
            if not label_dir.is_dir():
                continue
            lab = label_of(label_dir.name)
            if lab is None:
                avisos.append(f"Carpeta ignorada (no es 'correcta' ni 'incorrecta_*'): {label_dir}")
                continue
            vistos = {}   # repetidos dentro de la misma carpeta (el mismo video subido 2-3 veces)
            for vid in sorted(label_dir.iterdir()):
                # Drive a veces guarda los videos sin extensión ("David", "miguel_1")
                es_video = vid.suffix.lower() in VIDEO_EXT or (vid.suffix == "" and not vid.name.startswith("."))
                if not vid.is_file() or not es_video:
                    continue
                huella = _huella(vid)
                if huella in vistos:
                    avisos.append(f"Video repetido (idéntico a {vistos[huella]}), se omite: {vid}")
                    continue
                vistos[huella] = vid
                jobs.append((ex, lab[0], lab[1], vid))
    return jobs, avisos


def _huella(path, n=1 << 20):
    """Tamaño + hash del primer y último MB: detecta el mismo video subido varias veces."""
    import hashlib
    size = path.stat().st_size
    h = hashlib.md5(str(size).encode())
    with open(path, "rb") as f:
        h.update(f.read(n))
        if size > n:
            f.seek(max(n, size - n))
            h.update(f.read(n))
    return h.hexdigest()


def sujeto_de(path):
    """Persona = lo que va antes del primer '_' en el nombre, en minúsculas y sin números ni "(1)" al final:
    "miguel_1.mp4" -> "miguel", "jose2" -> "jose", "emi (1)" (copia de Drive) -> "emi"."""
    import re
    nombre = Path(path).stem.split("_")[0].strip().lower()
    return re.sub(r"[\s\d()]+$", "", nombre) or nombre


def video_sequence(path, extractor, exercise):
    extractor.new_video()  # reinicia el seguimiento: cada video empieza desde cero
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, round(fps / TARGET_FPS))
    vec, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            lm = extractor.process(frame)
            if lm is not None:
                lm = puntos(extractor, lm)
                f, vis = frame_features(lm, exercise)
                if vis >= MIN_VISIBILITY:
                    vec.append(frame_vector(lm, f, exercise))
        i += 1
    cap.release()
    return np.array(vec)


def windows(seq):
    if len(seq) < MIN_FRAMES:
        return []
    if len(seq) < WINDOW_FRAMES:
        return [seq]
    return [seq[s:s + WINDOW_FRAMES] for s in range(0, len(seq) - WINDOW_FRAMES + 1, STRIDE_FRAMES)]


def save_sequences(path, seqs):
    """seqs: lista de (fila de muestras.csv, ventana (T, D)) → npz agrupado por ejercicio."""
    import config
    data = {"coords": np.array(config.COORDS)}
    for ex in sorted({r["ejercicio"] for r, _ in seqs}):
        sel = [(r, w) for r, w in seqs if r["ejercicio"] == ex]
        data[f"{ex}_X"] = np.stack([pad_window(w, WINDOW_FRAMES) for _, w in sel])
        for k in ("label", "tipo_error", "sujeto", "video"):
            data[f"{ex}_{k}"] = np.array([r[k] for r, _ in sel])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)


def rows_for_video(job, extractor):
    ex, label, error, vid = job
    vec = video_sequence(vid, extractor, ex)
    wins = windows(vec)
    rows, seqs = [], []
    for k, v in enumerate(wins):
        row = dict(ejercicio=ex, label=label, tipo_error=error,
                   sujeto=sujeto_de(vid), video=f"{vid.parent.name}/{vid.name}", ventana=k)
        rows.append(row)
        seqs.append((row, v))
    return f"{ex}/{vid.parent.name}/{vid.name}: {len(vec)} cuadros → {len(wins)} ventanas", rows, seqs


# --- procesamiento en paralelo: cada proceso tiene su propio detector de MediaPipe ---
_worker_extractor = None


def _init_worker():
    global _worker_extractor
    # MediaPipe escribe miles de avisos internos (C++) por stderr; en los procesos de trabajo se
    # silencian. Los errores de Python igual llegan al proceso principal y se muestran.
    # Para verlos: EJ_VERBOSE=1 python src/extract_features.py ...
    if not os.environ.get("EJ_VERBOSE"):
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, 2)
        os.close(devnull)
    _worker_extractor = pose_utils.PoseExtractor()


def _work(job):
    return rows_for_video(job, _worker_extractor)


def _ckpt_file(ckpt, job):
    import config
    ex, _, _, vid = job
    return Path(ckpt) / f"{config.COORDS}__{ex}__{vid.parent.name}__{vid.stem}.pkl"


def _ckpt_save(ckpt, job, result):
    """Guarda el resultado de un video (escritura atómica: si se corta a la mitad no queda roto)."""
    f = _ckpt_file(ckpt, job)
    tmp = f.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(result, fh)
    os.replace(tmp, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed/muestras.csv", help="CSV con una fila por ventana")
    ap.add_argument("--sequences", default=None,
                    help="npz con los vectores para la MLP (por defecto: secuencias.npz junto al CSV)")
    ap.add_argument("--exercise", choices=EXERCISES, default=None, help="procesar solo este ejercicio")
    ap.add_argument("--workers", type=int, default=1, help="procesos en paralelo (≈ núcleos del CPU)")
    ap.add_argument("--checkpoint", default=None,
                    help="carpeta donde se guarda cada video ya procesado; si la corrida se corta, "
                         "al volver a correr con la misma carpeta continúa donde se quedó")
    ap.add_argument("--coords", choices=["2d", "3d"], default=None,
                    help="puntos de la imagen (2d, de lado; por defecto) o world de MediaPipe (3d)")
    args = ap.parse_args()
    if args.coords:
        import config
        os.environ["EJ_COORDS"] = config.COORDS = args.coords   # también para los procesos en paralelo
    import config
    print(f"Puntos: {config.COORDS} | MediaPipe {config.POSE_MODEL}")

    jobs, avisos = find_videos(args.raw, args.exercise)
    for a in avisos:
        print("AVISO:", a)
    if not jobs:
        print("No se encontraron videos. Revisa la estructura de data/raw (ver data/README.md).")
        return
    rows, seqs, total = [], [], len(jobs)
    hechos = 0
    if args.checkpoint:
        Path(args.checkpoint).mkdir(parents=True, exist_ok=True)
        pendientes = []
        for job in jobs:
            try:
                with open(_ckpt_file(args.checkpoint, job), "rb") as fh:
                    _, r, sq = pickle.load(fh)
                rows += r
                seqs += sq
                hechos += 1
            except (FileNotFoundError, EOFError, pickle.UnpicklingError):
                pendientes.append(job)
        if hechos:
            print(f"Checkpoint: {hechos} videos ya procesados en {args.checkpoint}, se continúa con el resto")
        jobs = pendientes
    print(f"{len(jobs)} videos por procesar con {args.workers} proceso(s)\n")
    if not jobs:
        pass   # todo estaba en el checkpoint
    elif args.workers > 1:
        pose_utils.ensure_model()  # descargar una sola vez antes de lanzar los procesos
        with Pool(args.workers, initializer=_init_worker) as pool:
            resultados = zip(jobs, pool.imap(_work, jobs, chunksize=4))
            for n, (job, (msg, r, sq)) in enumerate(resultados, hechos + 1):
                print(f"[{n}/{total}] {msg}")
                rows += r
                seqs += sq
                if args.checkpoint:
                    _ckpt_save(args.checkpoint, job, (msg, r, sq))
    else:
        extractor = pose_utils.PoseExtractor()
        for n, job in enumerate(jobs, hechos + 1):
            msg, r, sq = rows_for_video(job, extractor)
            print(f"[{n}/{total}] {msg}")
            rows += r
            seqs += sq
            if args.checkpoint:
                _ckpt_save(args.checkpoint, job, (msg, r, sq))
        extractor.close()

    if not rows:
        print("Ningún video dio ventanas válidas (¿se ve el cuerpo completo?).")
        return
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    seq_path = Path(args.sequences) if args.sequences else out.with_name(
        "secuencias.npz" if out.name == "muestras.csv" else out.stem + "_secuencias.npz")
    save_sequences(seq_path, seqs)
    df = pd.DataFrame(rows)
    print(f"Vectores para la MLP: {seq_path}")
    print("\nMuestras (ventanas de 2 s) por ejercicio y clase:")
    print(df.groupby(["ejercicio", "label"]).size().unstack(fill_value=0)
          .rename(columns={0: "mal hecho", 1: "bien hecho"}).assign(total=lambda t: t.sum(axis=1)).to_string())
    sin = total - len({(r["ejercicio"], r["video"]) for r in rows})
    print(f"\nGuardado: {out} ({len(rows)} ventanas de {total - sin} videos; {sin} videos sin ventanas)")


if __name__ == "__main__":
    main()
