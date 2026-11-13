"""Ángulos y features geométricas a partir de los landmarks de MediaPipe Pose.

`lm` es un arreglo (33, 4) con [x_px, y_px, z, visibilidad] por landmark.
Se usan solo x, y en píxeles (vista lateral). Se toma el lado del cuerpo
(izquierdo o derecho) con mayor visibilidad, porque en vista lateral el otro
lado queda tapado.
"""
import numpy as np

# Índices de MediaPipe Pose
SIDES = {
    "izq": dict(hombro=11, codo=13, muneca=15, cadera=23, rodilla=25, tobillo=27),
    "der": dict(hombro=12, codo=14, muneca=16, cadera=24, rodilla=26, tobillo=28),
}

FEATURES = {
    "lagartija": ["angulo_codo", "angulo_cuerpo", "desv_cadera"],
    "sentadilla": ["angulo_rodilla", "angulo_cadera", "inclinacion_torso", "rodilla_adelante"],
    "plancha": ["angulo_cuerpo", "desv_cadera", "angulo_codo"],
}
EXERCISES = list(FEATURES)
STATS = ["min", "max", "mean", "std", "range"]


def angle(a, b, c):
    """Ángulo en grados en el vértice b, formado por a-b-c."""
    a, b, c = (np.asarray(v, dtype=float) for v in (a, b, c))
    ba, bc = a - b, c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def pick_side(lm):
    vis = {s: float(np.mean([lm[i, 3] for i in idx.values()])) for s, idx in SIDES.items()}
    side = max(vis, key=vis.get)
    return side, vis[side]


def hip_deviation(hombro, cadera, tobillo):
    """Desviación de la cadera respecto a la línea hombro-tobillo, normalizada por
    la longitud del cuerpo. Positivo = cadera ARRIBA de la línea (cadera alta),
    negativo = cadera ABAJO (cadera caída). Asume vista lateral."""
    cuerpo = np.linalg.norm(tobillo - hombro) + 1e-9
    dx = tobillo[0] - hombro[0]
    if abs(dx) < 1e-6:
        return 0.0
    t = (cadera[0] - hombro[0]) / dx
    y_linea = hombro[1] + t * (tobillo[1] - hombro[1])
    return float((y_linea - cadera[1]) / cuerpo)  # en imagen, y crece hacia abajo


def frame_features(lm, exercise):
    """Devuelve (dict de features, visibilidad media del lado usado)."""
    side, vis = pick_side(lm)
    p = {k: np.asarray(lm[v, :2], dtype=float) for k, v in SIDES[side].items()}
    sh, el, wr = p["hombro"], p["codo"], p["muneca"]
    hp, kn, an = p["cadera"], p["rodilla"], p["tobillo"]

    if exercise == "lagartija":
        f = {
            "angulo_codo": angle(sh, el, wr),
            "angulo_cuerpo": angle(sh, hp, an),
            "desv_cadera": hip_deviation(sh, hp, an),
        }
    elif exercise == "plancha":
        f = {
            "angulo_cuerpo": angle(sh, hp, an),
            "desv_cadera": hip_deviation(sh, hp, an),
            "angulo_codo": angle(sh, el, wr),
        }
    elif exercise == "sentadilla":
        pierna = np.linalg.norm(hp - an) + 1e-9
        f = {
            "angulo_rodilla": angle(hp, kn, an),
            "angulo_cadera": angle(sh, hp, kn),
            "inclinacion_torso": angle(sh, hp, hp + np.array([0.0, -1.0])),  # 0 = erguido
            "rodilla_adelante": float(abs(kn[0] - an[0]) / pierna),
        }
    else:
        raise ValueError(f"Ejercicio desconocido: {exercise}")
    return f, vis


def aggregate_names(exercise):
    return [f"{n}_{s}" for n in FEATURES[exercise] for s in STATS]


def aggregate(seq, exercise):
    """seq: (T, F) → dict con min, max, media, desv. est. y rango por feature."""
    seq = np.asarray(seq, dtype=float)
    out = {}
    for j, n in enumerate(FEATURES[exercise]):
        c = seq[:, j]
        out[f"{n}_min"] = float(c.min())
        out[f"{n}_max"] = float(c.max())
        out[f"{n}_mean"] = float(c.mean())
        out[f"{n}_std"] = float(c.std())
        out[f"{n}_range"] = float(c.max() - c.min())
    return out
