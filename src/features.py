"""Ángulos y features geométricas a partir de las coordenadas 3D de MediaPipe Pose.

`lm` es un arreglo (33, 4) con [x, y, z, visibilidad] por landmark, en las coordenadas
"world" de MediaPipe: metros, con el origen en el centro de la cadera, x a la derecha,
y hacia ABAJO y z hacia la cámara.

¿Por qué 3D? Los ángulos medidos en 3D casi no cambian con la posición de la cámara.
Así sirven igual para los videos de QEVD (grabados de frente), para Mendeley (de perfil)
y para la webcam de la demo. En 2D, la perspectiva deformaba los ángulos si no se grababa
de perfil.

Cada feature se calcula con el lado izquierdo y con el derecho, y se promedia pesando
por la visibilidad de cada lado: de frente se usan los dos, de perfil domina el que se ve.
"""
import numpy as np

# Índices de MediaPipe Pose
SIDES = {
    "izq": dict(hombro=11, codo=13, muneca=15, cadera=23, rodilla=25, tobillo=27, talon=29, punta=31),
    "der": dict(hombro=12, codo=14, muneca=16, cadera=24, rodilla=26, tobillo=28, talon=30, punta=32),
}
UP = np.array([0.0, -1.0, 0.0])   # "arriba" en coordenadas world (y crece hacia abajo)

FEATURES = {
    "lagartija": ["angulo_codo", "angulo_cuerpo", "desv_cadera"],
    "sentadilla": ["angulo_rodilla", "angulo_cadera", "inclinacion_torso", "profundidad",
                   "rodilla_adelante", "apertura_rodillas"],
    "plancha": ["angulo_cuerpo", "desv_cadera", "angulo_codo"],
}
EXERCISES = list(FEATURES)
STATS = ["min", "max", "mean", "std", "range"]

# Landmarks que tienen que verse para cada ejercicio (para calcular la visibilidad)
_JOINTS = {
    "lagartija": ["hombro", "codo", "muneca", "cadera", "tobillo"],
    "plancha": ["hombro", "codo", "muneca", "cadera", "tobillo"],
    "sentadilla": ["hombro", "cadera", "rodilla", "tobillo"],
}


def angle(a, b, c):
    """Ángulo en grados en el vértice b, formado por a-b-c (sirve en 2D o 3D)."""
    a, b, c = (np.asarray(v, dtype=float) for v in (a, b, c))
    ba, bc = a - b, c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def hip_deviation(hombro, cadera, tobillo, up=UP):
    """Qué tan arriba o abajo queda la cadera de la línea hombro-tobillo, normalizado por
    la longitud del cuerpo. Positivo = cadera ALTA, negativo = cadera CAÍDA.

    Se toma la parte de la desviación que apunta hacia "arriba" (perpendicular al cuerpo),
    así no importa desde dónde mire la cámara."""
    hombro, cadera, tobillo = (np.asarray(v, dtype=float) for v in (hombro, cadera, tobillo))
    eje = tobillo - hombro
    largo = np.linalg.norm(eje) + 1e-9
    eje = eje / largo
    desv = (cadera - hombro) - np.dot(cadera - hombro, eje) * eje   # componente perpendicular
    arriba = up - np.dot(up, eje) * eje                              # "arriba" perpendicular al cuerpo
    n = np.linalg.norm(arriba)
    if n < 1e-6:          # cuerpo vertical: no hay "arriba" respecto a la línea
        return 0.0
    return float(np.dot(desv, arriba / n) / largo)


def _side_features(p, exercise):
    sh, el, wr = p["hombro"], p["codo"], p["muneca"]
    hp, kn, an = p["cadera"], p["rodilla"], p["tobillo"]
    if exercise in ("lagartija", "plancha"):
        return {
            "angulo_codo": angle(sh, el, wr),
            "angulo_cuerpo": angle(sh, hp, an),
            "desv_cadera": hip_deviation(sh, hp, an),
        }
    if exercise == "sentadilla":
        pierna = np.linalg.norm(hp - kn) + np.linalg.norm(kn - an) + 1e-9
        muslo = np.linalg.norm(hp - kn) + 1e-9
        # dirección del pie en el piso (talón -> punta), sin la componente vertical
        pie = p["punta"] - p["talon"]
        pie = pie - np.dot(pie, UP) * UP
        pie = pie / (np.linalg.norm(pie) + 1e-9)
        return {
            "angulo_rodilla": angle(hp, kn, an),
            "angulo_cadera": angle(sh, hp, kn),
            "inclinacion_torso": angle(sh, hp, hp + UP),             # 0 = torso erguido
            "profundidad": float(np.dot(kn - hp, UP) / muslo),       # >0 cadera abajo de la rodilla
            "rodilla_adelante": float(np.dot(kn - an, pie) / pierna),  # rodilla pasa la punta del pie
        }
    raise ValueError(f"Ejercicio desconocido: {exercise}")


def frame_features(lm, exercise):
    """Devuelve (dict de features, visibilidad) para un cuadro.

    La visibilidad es la media de los puntos que necesita el ejercicio, tomando en cada
    articulación el lado que mejor se ve."""
    if exercise not in FEATURES:
        raise ValueError(f"Ejercicio desconocido: {exercise}")
    lm = np.asarray(lm, dtype=float)
    pts = {s: {k: lm[i, :3] for k, i in idx.items()} for s, idx in SIDES.items()}
    w = {s: float(np.mean([lm[SIDES[s][j], 3] for j in _JOINTS[exercise]])) for s in SIDES}
    total = w["izq"] + w["der"]
    if total < 1e-9:
        w, total = {"izq": 0.5, "der": 0.5}, 1.0

    por_lado = {s: _side_features(pts[s], exercise) for s in SIDES}
    f = {k: (w["izq"] * por_lado["izq"][k] + w["der"] * por_lado["der"][k]) / total
         for k in por_lado["izq"]}

    if exercise == "sentadilla":
        # rodillas hacia adentro: separación de rodillas / separación de tobillos (≈1 normal)
        rod = np.linalg.norm(lm[25, :3] - lm[26, :3])
        tob = np.linalg.norm(lm[27, :3] - lm[28, :3]) + 1e-9
        f["apertura_rodillas"] = float(rod / tob)

    vis = float(np.mean([max(lm[SIDES["izq"][j], 3], lm[SIDES["der"][j], 3])
                         for j in _JOINTS[exercise]]))
    return {k: f[k] for k in FEATURES[exercise]}, vis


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


# --- Entrada para la CNN 1D: secuencia de vectores por cuadro ----------------------------
# Cada cuadro = los features del ejercicio + coordenadas 3D (x, y, z) de 12 articulaciones.
# Las coordenadas dejan que la CNN aprenda patrones que los ángulos a mano no capturan.
CNN_JOINTS = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]   # hombros, codos, muñecas, caderas, rodillas, tobillos
_JOINT_NAMES = {11: "hombro_izq", 12: "hombro_der", 13: "codo_izq", 14: "codo_der", 15: "muneca_izq",
                16: "muneca_der", 23: "cadera_izq", 24: "cadera_der", 25: "rodilla_izq", 26: "rodilla_der",
                27: "tobillo_izq", 28: "tobillo_der"}


def sequence_names(exercise):
    """Nombre de cada columna del vector por cuadro (en el orden de frame_vector)."""
    return FEATURES[exercise] + [f"{_JOINT_NAMES[j]}_{c}" for j in CNN_JOINTS for c in "xyz"]


def frame_vector(lm, feats, exercise):
    """Vector por cuadro para la CNN: features (dict de frame_features) + coordenadas 3D."""
    lm = np.asarray(lm, dtype=float)
    return np.concatenate([[feats[k] for k in FEATURES[exercise]], lm[CNN_JOINTS, :3].ravel()])


def pad_window(seq, length):
    """Rellena una ventana corta repitiendo el último cuadro (la CNN necesita largo fijo)."""
    seq = np.asarray(seq, dtype=np.float32)
    if len(seq) >= length:
        return seq[:length]
    return np.concatenate([seq, np.repeat(seq[-1:], length - len(seq), axis=0)])
