"""Revisa videos de un dataset externo y se queda solo con los grabados DE LADO.

Para cada video, MediaPipe heavy detecta a la persona en algunos cuadros y se mide desde qué
ángulo la ve la cámara:

  * de lado   -> los dos hombros (y las dos caderas) quedan casi encimados en la imagen
  * de frente -> quedan separados

    separacion = (|hombro_izq - hombro_der| + |cadera_izq - cadera_der|) / 2 / largo del torso
    grados     = arccos(separacion / SEPARACION_FRENTE)     90° = de lado, 0° = de frente

Uso (en Colab, después de subir el zip de Mendeley al Drive):
  python src/filtrar_vista.py --src /content/mendeley --dst data/raw --copiar
  python src/filtrar_vista.py --src mendeley.zip            (sin --copiar: solo el reporte)

Los videos se acomodan en data/raw/<ejercicio>/<correcta | incorrecta>/<sujeto>_<n>.mp4
(Mendeley solo dice bien o mal hecho, no qué error: van a la carpeta `incorrecta` sin tipo y
train_mlp los usa en el modelo bien/mal pero NO en el de tipo de error).
El ejercicio, la calidad y la persona se adivinan del nombre de las carpetas/archivos
(push-up -> lagartija, squat -> sentadilla, plank -> plancha; good/bad; S01, P04, subject_3...).
Siempre se escribe un reporte CSV con todos los videos y por qué se aceptó o no cada uno.
"""
import argparse
import csv
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}
SEPARACION_FRENTE = 0.55   # separación típica vista de frente (hombros ~0.35 m, caderas ~0.2 m, torso ~0.5 m)
MIN_GRADOS_LADO = 60       # >= 60° se considera de lado
MAX_GRADOS_FRENTE = 30     # <= 30° de frente; en medio, diagonal
MIN_DETECCION = 0.6        # % de cuadros revisados con persona
MIN_VIS_CADERA = 0.5

EJERCICIOS = [  # (palabras clave, ejercicio)  -- el orden importa
    (("push", "lagartij", "flexion"), "lagartija"),
    (("squat", "sentadill"), "sentadilla"),
    (("plank", "plancha"), "plancha"),
]
MALAS = ("incorrect", "bad", "wrong", "mal", "incorrecta")
BUENAS = ("correct", "good", "bien", "correcta")


def separacion(img):
    """img: (33, 4) en píxeles. Separación hombros/caderas entre largo del torso (None si no se puede)."""
    p = img[:, :2]
    hombros = np.linalg.norm(p[11] - p[12])
    caderas = np.linalg.norm(p[23] - p[24])
    torso = np.linalg.norm((p[11] + p[12]) / 2 - (p[23] + p[24]) / 2)
    if torso < 1e-6:
        return None
    return (hombros + caderas) / 2 / torso


def grados(sep):
    """Separación -> ángulo aproximado de la cámara (90 = de lado, 0 = de frente)."""
    return float(np.degrees(np.arccos(np.clip(sep / SEPARACION_FRENTE, 0.0, 1.0))))


def vista(g):
    if g >= MIN_GRADOS_LADO:
        return "lado"
    if g <= MAX_GRADOS_FRENTE:
        return "frente"
    return "diagonal"


def medir_video(path, extractor, cuadros=40):
    """Revisa `cuadros` cuadros repartidos en el video. Devuelve un dict con las medidas."""
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    idx = set(np.linspace(0, max(total - 1, 0), num=min(cuadros, max(total, 1))).astype(int)) if total else None
    extractor.new_video()
    seps, vis_cadera, revisados, detectados, i = [], [], 0, 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx is not None and i not in idx:
            i += 1
            continue
        i += 1
        revisados += 1
        if extractor.process(frame) is None:
            continue
        detectados += 1
        img = extractor.last_image
        vis_cadera.append(max(img[23, 3], img[24, 3]))
        s = separacion(img)
        if s is not None:
            seps.append(s)
        if idx is None and revisados >= cuadros:
            break
    cap.release()
    sep = float(np.median(seps)) if seps else float("nan")
    return dict(
        segundos=round(total / fps, 1) if total else 0,
        deteccion=round(detectados / revisados, 2) if revisados else 0.0,
        vis_cadera=round(float(np.median(vis_cadera)), 2) if vis_cadera else 0.0,
        separacion=round(sep, 3),
        grados=round(grados(sep), 1) if seps else float("nan"),
    )


def decidir(m, aceptar_diagonal=False):
    """(vista, sirve, motivo) a partir de las medidas de medir_video."""
    if m["deteccion"] < MIN_DETECCION:
        return "?", False, f"casi no se detecta a la persona ({m['deteccion']:.0%})"
    if np.isnan(m["grados"]):
        return "?", False, "no se pudo medir el ángulo"
    v = vista(m["grados"])
    if m["vis_cadera"] < MIN_VIS_CADERA:
        return v, False, f"la cadera casi no se ve (visibilidad {m['vis_cadera']})"
    if v == "lado" or (aceptar_diagonal and v == "diagonal"):
        return v, True, "ok"
    return v, False, f"cámara {v} ({m['grados']}°)"


def adivinar(path, raiz):
    """(ejercicio, calidad, sujeto) a partir de la ruta relativa. None si no se reconoce."""
    rel = str(Path(path).relative_to(raiz).with_suffix("")).lower().replace("-", "").replace(" ", "")
    ex = next((e for claves, e in EJERCICIOS if any(c.replace("-", "") in rel for c in claves)), None)
    partes = re.split(r"[\\/_.]", rel)
    if any(p.startswith(m) for p in partes for m in MALAS):
        calidad = "incorrecta"
    elif any(p.startswith(b) for p in partes for b in BUENAS):
        calidad = "correcta"
    else:
        calidad = None
    s = re.search(r"(?<![a-z])(?:subject|sujeto|persona|participant|s|p)_?(\d{1,3})(?!\d)", rel)
    sujeto = f"ext{int(s.group(1)):02d}" if s else None
    return ex, calidad, sujeto


def listar_videos(src):
    """Devuelve (raíz, lista de videos). Si src es un zip, lo descomprime a una carpeta temporal."""
    src = Path(src)
    if src.suffix.lower() == ".zip":
        tmp = Path(tempfile.mkdtemp(prefix="externo_"))
        with zipfile.ZipFile(src) as z:
            z.extractall(tmp)
        for inner in list(tmp.rglob("*.zip")):   # Mendeley a veces trae zips dentro del zip
            with zipfile.ZipFile(inner) as z:
                z.extractall(inner.with_suffix(""))
        src = tmp
    vids = sorted(p for p in src.rglob("*") if p.suffix.lower() in VIDEO_EXT)
    return src, vids


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="carpeta o .zip con los videos")
    ap.add_argument("--dst", default="data/raw", help="a dónde copiar los que sirven")
    ap.add_argument("--copiar", action="store_true", help="copiar los videos de lado a --dst")
    ap.add_argument("--diagonal", action="store_true", help="aceptar también los de diagonal")
    ap.add_argument("--reporte", default="results/vista_externos.csv")
    ap.add_argument("--cuadros", type=int, default=40, help="cuadros revisados por video")
    ap.add_argument("--model", default=None, help="lite / full / heavy (por defecto heavy)")
    args = ap.parse_args()

    from pose_utils import PoseExtractor

    raiz, vids = listar_videos(args.src)
    print(f"{len(vids)} videos en {args.src}")
    ext = PoseExtractor(args.model)
    filas, numeros, resumen = [], {}, {}
    for k, v in enumerate(vids, 1):
        ex, calidad, sujeto = adivinar(v, raiz)
        m = medir_video(v, ext, args.cuadros)
        vista_, sirve, motivo = decidir(m, args.diagonal)
        if sirve and ex is None:
            sirve, motivo = False, "no reconocí el ejercicio (o no es lagartija/sentadilla/plancha)"
        elif sirve and calidad is None:
            sirve, motivo = False, "no reconocí si es bien o mal hecho"
        destino = ""
        if sirve and args.copiar:
            sujeto = sujeto or "ext"
            n = numeros[(ex, calidad, sujeto)] = numeros.get((ex, calidad, sujeto), 0) + 1
            dst = Path(args.dst) / ex / calidad / f"{sujeto}_{n:03d}{v.suffix.lower()}"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(v, dst)
            destino = str(dst)
        filas.append(dict(video=str(v.relative_to(raiz)), ejercicio=ex or "", calidad=calidad or "",
                          sujeto=sujeto or "", vista=vista_, sirve=int(sirve), motivo=motivo,
                          destino=destino, **m))
        clave = (ex or "?", vista_)
        resumen[clave] = resumen.get(clave, 0) + 1
        print(f"[{k}/{len(vids)}] {v.name}: {vista_} {m['grados']}° -> {'SIRVE' if sirve else 'no'} ({motivo})")
    ext.close()

    Path(args.reporte).parent.mkdir(parents=True, exist_ok=True)
    with open(args.reporte, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]) if filas else ["video"])
        w.writeheader()
        w.writerows(filas)

    print("\nVideos por ejercicio y vista:")
    for (ex, vi), n in sorted(resumen.items()):
        print(f"  {ex:<11} {vi:<9} {n}")
    utiles = [r for r in filas if r["sirve"]]
    print(f"\nSirven: {len(utiles)} de {len(filas)}  (reporte: {args.reporte})")
    for ex in sorted({r['ejercicio'] for r in utiles}):
        b = sum(r["calidad"] == "correcta" for r in utiles if r["ejercicio"] == ex)
        print(f"  {ex}: {b} bien hechos, {sum(r['ejercicio'] == ex for r in utiles) - b} mal hechos")


if __name__ == "__main__":
    main()
