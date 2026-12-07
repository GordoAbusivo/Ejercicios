"""Grabar el dataset propio con la cámara.

  python src/grabar.py --exercise plancha --clase correcta --persona miguel
  python src/grabar.py --exercise lagartija --clase incorrecta_cadera_caida --persona ana --segundos 30
  python src/grabar.py --conteo                       # solo muestra cuántas muestras van

Cada toma se guarda en data/raw/<ejercicio>/<clase>/<persona>_<n>.mp4, lista para extract_features.py.

Controles: ESPACIO = empezar una toma (cuenta regresiva y luego graba), q = salir.
Mientras graba muestra el esqueleto de MediaPipe y avisa si no se ve el cuerpo completo: esos cuadros
no cuentan como muestras. Al terminar cada toma dice cuántas muestras lleva el ejercicio y cuántas faltan
para el mínimo de la práctica (config.MIN_MUESTRAS).

Una muestra = ventana de 2 s (30 cuadros a 15 fps) que avanza de segundo en segundo, así que un video de
20 s da unas 19 muestras. (El conteo de aquí es una estimación por duración; extract_features.py da el
conteo real, descontando los cuadros donde no se veía el cuerpo.)

Cómo grabar: cámara FIJA y DE LADO (perfil), a la altura de la cadera, a 2-3 m, con el cuerpo completo
a cuadro. Ver data/README.md.
"""
import argparse
import re
import time
from pathlib import Path

import cv2

from config import CLASES, MIN_FRAMES, MIN_MUESTRAS, MIN_VISIBILITY, STRIDE_FRAMES, TARGET_FPS, WINDOW_FRAMES
from features import EXERCISES, frame_features
from pose_utils import PoseExtractor


def muestras_por_cuadros(n):
    """Ventanas que salen de n cuadros (a TARGET_FPS), igual que extract_features.windows."""
    if n < MIN_FRAMES:
        return 0
    if n < WINDOW_FRAMES:
        return 1
    return (n - WINDOW_FRAMES) // STRIDE_FRAMES + 1


def muestras_de_video(path):
    cap = cv2.VideoCapture(str(path))
    frames, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS) or 30
    cap.release()
    return muestras_por_cuadros(int(frames / max(1, round(fps / TARGET_FPS))))


def conteo(raw="data/raw", exercise=None):
    """{ejercicio: {clase: (videos, muestras)}} contando los videos que ya hay."""
    from extract_features import find_videos   # mismas reglas que la extracción (sin extensión, repetidos)
    out = {ex: {c: (0, 0) for c in CLASES[ex]} for ex in ([exercise] if exercise else EXERCISES)}
    jobs, _ = find_videos(raw, exercise)
    for ex, label, err, vid in jobs:
        if ex not in out:
            continue
        clase = "correcta" if label == 1 else ("incorrecta_" + err if err else "incorrecta")
        n, m = out[ex].get(clase, (0, 0))
        out[ex][clase] = (n + 1, m + muestras_de_video(vid))
    return out


def imprimir_conteo(c):
    for ex, clases in c.items():
        total = sum(m for _, m in clases.values())
        bien = clases.get("correcta", (0, 0))[1]
        estado = "OK" if total >= MIN_MUESTRAS else f"faltan {MIN_MUESTRAS - total}"
        print(f"\n{ex}: {total} muestras ({estado}) | bien hecho {bien} · mal hecho {total - bien}")
        for clase, (v, m) in clases.items():
            print(f"   {clase:30s} {v:3d} videos  {m:4d} muestras")


def siguiente_nombre(carpeta, persona):
    n = [int(m.group(1)) for p in carpeta.glob(f"{persona}_*.mp4")
         if (m := re.fullmatch(rf"{re.escape(persona)}_(\d+)", p.stem))]
    return carpeta / f"{persona}_{(max(n) + 1) if n else 1:03d}.mp4"


def _texto(img, t, y, color=(255, 255, 255), escala=0.8):
    cv2.putText(img, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, escala, (0, 0, 0), 4)
    cv2.putText(img, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, escala, color, 2)


def grabar_toma(cap, ext, exercise, destino, segundos, cuenta, ventana=True, es_archivo=False):
    """Cuenta regresiva + grabación. Devuelve (cuadros grabados, cuadros con cuerpo completo).
    Con la cámara el tiempo es el del reloj; si la fuente es un video (pruebas), el del video."""
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    writer, t0, total, buenos, leidos = None, time.time(), 0, 0, 0
    ext.new_video()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        leidos += 1
        limpio = frame.copy()
        lm = ext.process(frame)
        visible = lm is not None and frame_features(lm, exercise)[1] >= MIN_VISIBILITY
        ext.draw(frame)
        t = leidos / fps if es_archivo else time.time() - t0
        if t < cuenta:
            _texto(frame, f"Preparate... {int(cuenta - t) + 1}", 40, (0, 255, 255), 1.1)
        else:
            if writer is None:
                h, w = limpio.shape[:2]
                destino.parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(str(destino), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            writer.write(limpio)
            total += 1
            buenos += visible
            _texto(frame, f"GRABANDO {t - cuenta:4.1f}/{segundos} s", 40, (0, 0, 255), 1.0)
            if t - cuenta >= segundos:
                break
        if not visible:
            _texto(frame, "No se ve el cuerpo completo", 80, (0, 165, 255))
        if ventana:
            cv2.imshow("Grabar dataset", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    if writer:
        writer.release()
    return total, buenos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exercise", choices=EXERCISES)
    ap.add_argument("--clase", help="correcta o incorrecta_<error> (ver config.CLASES)")
    ap.add_argument("--persona", help="tu prefijo, siempre el mismo (p. ej. miguel)")
    ap.add_argument("--segundos", type=float, default=20, help="duración de cada toma")
    ap.add_argument("--cuenta", type=float, default=5, help="segundos de cuenta regresiva")
    ap.add_argument("--camara", default="0", help="índice de la cámara o un video (para probar)")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--tomas", type=int, default=0, help="con --no-window: cuántas tomas grabar")
    ap.add_argument("--no-window", action="store_true", help="sin ventana: graba --tomas tomas seguidas")
    ap.add_argument("--conteo", action="store_true", help="solo mostrar el conteo de muestras")
    args = ap.parse_args()

    if args.conteo:
        imprimir_conteo(conteo(args.raw, args.exercise))
        return
    if not (args.exercise and args.clase and args.persona):
        ap.error("faltan --exercise, --clase y --persona (o usa --conteo)")
    if args.clase not in CLASES[args.exercise]:
        ap.error(f"--clase para {args.exercise} debe ser una de: {', '.join(CLASES[args.exercise])}")
    persona = re.sub(r"[^a-z0-9]", "", args.persona.lower())
    carpeta = Path(args.raw) / args.exercise / args.clase

    cap = cv2.VideoCapture(int(args.camara) if args.camara.isdigit() else args.camara)
    ext = PoseExtractor()
    print(f"{args.exercise} / {args.clase} / {persona} — ESPACIO para grabar una toma de {args.segundos:g} s, q para salir")
    hechas = 0
    try:
        while True:
            if args.no_window:
                if hechas >= args.tomas:
                    break
            else:
                ok, frame = cap.read()
                if not ok:
                    break
                lm = ext.process(frame)
                ext.draw(frame)
                _texto(frame, f"{args.exercise} | {args.clase.replace('_', ' ')} | {persona}", 30)
                _texto(frame, "ESPACIO = grabar   q = salir", 65, (0, 255, 255), 0.7)
                if lm is None or frame_features(lm, args.exercise)[1] < MIN_VISIBILITY:
                    _texto(frame, "No se ve el cuerpo completo", 100, (0, 165, 255))
                cv2.imshow("Grabar dataset", frame)
                k = cv2.waitKey(1) & 0xFF
                if k == ord("q"):
                    break
                if k != ord(" "):
                    continue
            destino = siguiente_nombre(carpeta, persona)
            total, buenos = grabar_toma(cap, ext, args.exercise, destino, args.segundos, args.cuenta,
                                        ventana=not args.no_window, es_archivo=not args.camara.isdigit())
            hechas += 1
            if total == 0:
                print("La cámara no dio cuadros; no se guardó nada.")
                break
            pct = 100 * buenos / total
            print(f"Guardado {destino} ({total} cuadros, cuerpo completo en {pct:.0f} %)"
                  + ("  ← repítela: casi no se ve el cuerpo" if pct < 60 else ""))
            imprimir_conteo(conteo(args.raw, args.exercise))
    finally:
        cap.release()
        ext.close()
        if not args.no_window:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
