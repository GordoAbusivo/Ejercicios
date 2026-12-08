"""¿MediaPipe vio bien el cuerpo en cada video? Tabla + hojas de imágenes con el esqueleto dibujado.

1) Tabla (rápida, sin volver a pasar MediaPipe): compara la duración de cada video con cuántos cuadros
   quedaron válidos en la extracción (los que guardó el checkpoint). Un cuadro es válido cuando se ve el
   cuerpo completo; si un video tiene pocos válidos, MediaPipe no lo vio bien (encuadre, luz, fondo...).

2) Hojas (--hojas): de cada video toma unos cuadros repartidos, les pasa MediaPipe heavy y dibuja el
   esqueleto. Marco VERDE = cuerpo completo (el cuadro cuenta); ROJO = no lo vio bien. Una imagen por carpeta
   (ejercicio/clase), con un renglón por video, para revisarlas a ojo.

Uso (en Colab, después del paso 3 del notebook):
  python src/revisar_deteccion.py --checkpoint "$OUT_DIR/checkpoint"
  python src/revisar_deteccion.py --checkpoint "$OUT_DIR/checkpoint" --hojas results/deteccion --cuadros 5
"""
import argparse
import pickle
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from config import MIN_VISIBILITY, TARGET_FPS  # noqa: E402


def duracion(path):
    cap = cv2.VideoCapture(str(path))
    n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS) or 30
    cap.release()
    return float(n / fps) if n > 0 else 0.0


def validos_del_checkpoint(ckpt, job):
    """Cuadros válidos que reportó la extracción para ese video (None si no está en el checkpoint)."""
    from extract_features import _ckpt_file
    try:
        with open(_ckpt_file(ckpt, job), "rb") as fh:
            msg, _, _ = pickle.load(fh)
    except (FileNotFoundError, EOFError, pickle.UnpicklingError):
        return None
    m = re.search(r"(\d+) cuadros", msg)
    return int(m.group(1)) if m else None


def tabla(jobs, ckpt):
    filas = []
    for ex, label, err, vid in jobs:
        seg = duracion(vid)
        esperados = int(round(seg * TARGET_FPS))
        val = validos_del_checkpoint(ckpt, (ex, label, err, vid)) if ckpt else None
        pct = (val / esperados) if (val is not None and esperados) else np.nan
        estado = ("?" if np.isnan(pct) else "BIEN" if pct >= 0.8 else "REGULAR" if pct >= 0.5 else "REVISAR")
        filas.append(dict(ejercicio=ex, clase=vid.parent.name, video=vid.name, segundos=round(seg, 1),
                          cuadros_validos=val, porcentaje=round(100 * pct) if not np.isnan(pct) else None,
                          estado=estado))
    return pd.DataFrame(filas)


def hoja_de_carpeta(videos, ex, extractor, n_cuadros, alto=200):
    """Imagen con un renglón por video: n cuadros con el esqueleto y un marco verde/rojo."""
    from features import frame_features, puntos
    renglones = []
    for vid in videos:
        cap = cv2.VideoCapture(str(vid))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        extractor.new_video()
        fotos, n_ok = [], 0
        for idx in np.linspace(0, total - 1, n_cuadros + 2)[1:-1].astype(int):   # sin el primero ni el último
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok:
                continue
            lm = extractor.process(frame)
            completo = False
            if lm is not None:
                f, vis = frame_features(puntos(extractor, lm), ex)
                completo = vis >= MIN_VISIBILITY
                extractor.draw(frame)
            h, w = frame.shape[:2]
            frame = cv2.resize(frame, (max(1, int(w * alto / h)), alto))
            n_ok += completo
            color = (0, 200, 0) if completo else (0, 0, 230)
            cv2.rectangle(frame, (0, 0), (frame.shape[1] - 1, alto - 1), color, 6)
            fotos.append(frame)
        cap.release()
        etiqueta = np.full((alto, 170, 3), 255, np.uint8)
        for k, txt in enumerate([vid.name[:18], f"{n_ok}/{len(fotos)} completos"]):
            cv2.putText(etiqueta, txt, (6, 30 + 26 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        renglones.append(np.hstack([etiqueta] + fotos) if fotos else etiqueta)
    ancho = max(r.shape[1] for r in renglones)
    renglones = [np.pad(r, ((0, 4), (0, ancho - r.shape[1]), (0, 0)), constant_values=255) for r in renglones]
    return np.vstack(renglones)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--checkpoint", default=None, help="carpeta checkpoint de la extracción (para la tabla)")
    ap.add_argument("--coords", choices=["2d", "3d"], default=None)
    ap.add_argument("--exercise", default=None)
    ap.add_argument("--out", default="results/deteccion_por_video.csv")
    ap.add_argument("--hojas", default=None, help="carpeta donde guardar las hojas con el esqueleto")
    ap.add_argument("--cuadros", type=int, default=5, help="cuadros por video en las hojas")
    args = ap.parse_args()
    if args.coords:
        config.COORDS = args.coords

    from extract_features import find_videos
    jobs, _ = find_videos(args.raw, args.exercise)
    t = tabla(jobs, args.checkpoint)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(args.out, index=False)
    pd.set_option("display.width", 200)
    print(t.to_string(index=False))
    print("\nResumen:", t.estado.value_counts().to_dict(),
          "| BIEN ≥ 80 % de cuadros con el cuerpo completo, REGULAR 50-80 %, REVISAR < 50 %")
    malos = t[t.estado == "REVISAR"]
    if len(malos):
        print("\nRevisa estos videos (MediaPipe casi no vio el cuerpo completo):")
        for _, r in malos.iterrows():
            print(f"  {r.ejercicio}/{r.clase}/{r.video}  ({r.porcentaje} %)")

    if args.hojas:
        import pose_utils
        out = Path(args.hojas)
        out.mkdir(parents=True, exist_ok=True)
        ext = pose_utils.PoseExtractor()
        carpetas = {}
        for ex, label, err, vid in jobs:
            carpetas.setdefault((ex, vid.parent.name), []).append(vid)
        for (ex, clase), vids in sorted(carpetas.items()):
            img = hoja_de_carpeta(vids, ex, ext, args.cuadros)
            destino = out / f"{ex}__{clase}.jpg"
            cv2.imwrite(str(destino), img, [cv2.IMWRITE_JPEG_QUALITY, 80])
            print("hoja:", destino)
        ext.close()


if __name__ == "__main__":
    main()
