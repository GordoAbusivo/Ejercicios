"""Vectores de la persona a partir de MediaPipe Pose: lo que recibe la MLP.

`lm` es un arreglo (33, 4) con [x, y, z, visibilidad] por landmark, con y hacia ABAJO.
Con COORDS = "2d" (el que se usa) son los puntos de la imagen de la cámara de lado, ya
preparados por `puntos_lado`: z = 0, centrados en la cadera, escalados por el largo del torso
y volteados para que la persona siempre mire hacia +x. Con "3d" son los puntos "world" de
MediaPipe (metros, origen en la cadera, z hacia la cámara).

El vector de cada cuadro (frame_vector) tiene:
  1. unos pocos ángulos del ejercicio (codo, alineación del cuerpo, cadera, rodilla…),
  2. las coordenadas 3D (x, y, z) de 12 articulaciones: hombros, codos, muñecas, caderas,
     rodillas y tobillos, y
  3. la visibilidad de esas 12 articulaciones (qué tan seguro está MediaPipe de cada punto:
     baja cuando el punto está tapado y lo está adivinando).

Cada ángulo se calcula con el lado izquierdo y con el derecho y se promedia pesando por la
visibilidad de cada lado.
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
        f["apertura_rodillas"] = float(np.clip(rod / tob, 0.0, 3.0))   # de lado casi no se mide

    vis = float(np.mean([max(lm[SIDES["izq"][j], 3], lm[SIDES["der"][j], 3])
                         for j in _JOINTS[exercise]]))
    return {k: f[k] for k in FEATURES[exercise]}, vis


# --- Puntos que usa la MLP ------------------------------------------------------------------
def puntos_lado(img):
    """Puntos de la IMAGEN (33, 4) [x_px, y_px, z, vis] -> 2D listos para la MLP:
    z = 0, origen en el centro de la cadera, escala = largo del torso (hombros-cadera) y
    volteados en x para que la persona mire siempre hacia +x (nariz delante de las orejas).
    Así da igual la distancia a la cámara, la resolución o si te grabaste mirando a la izquierda."""
    lm = np.array(img, dtype=float, copy=True)
    lm[:, 2] = 0.0
    cadera = (lm[23, :2] + lm[24, :2]) / 2
    hombros = (lm[11, :2] + lm[12, :2]) / 2
    torso = np.linalg.norm(hombros - cadera) + 1e-6
    lm[:, :2] = (lm[:, :2] - cadera) / torso
    if lm[0, 0] < (lm[7, 0] + lm[8, 0]) / 2:      # mira hacia la izquierda -> voltear
        lm[:, 0] *= -1
    return lm


def puntos(extractor, lm_world, coords=None):
    """Los puntos del último cuadro que procesó `extractor`, en el sistema que usa la MLP."""
    from config import COORDS
    if (coords or COORDS) == "3d":
        return lm_world
    return puntos_lado(extractor.last_image)


# --- Vector por cuadro: ángulos del ejercicio + coordenadas 3D de 12 articulaciones ---------
JOINTS = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]   # hombros, codos, muñecas, caderas, rodillas, tobillos
_JOINT_NAMES = {11: "hombro_izq", 12: "hombro_der", 13: "codo_izq", 14: "codo_der", 15: "muneca_izq",
                16: "muneca_der", 23: "cadera_izq", 24: "cadera_der", 25: "rodilla_izq", 26: "rodilla_der",
                27: "tobillo_izq", 28: "tobillo_der"}


def sequence_names(exercise):
    """Nombre de cada columna del vector por cuadro (en el orden de frame_vector)."""
    return (FEATURES[exercise] + [f"{_JOINT_NAMES[j]}_{c}" for j in JOINTS for c in "xyz"]
            + [f"{_JOINT_NAMES[j]}_vis" for j in JOINTS])


def frame_vector(lm, feats, exercise):
    """Vector de la persona en un cuadro: ángulos (dict de frame_features) + coordenadas (x, y, z;
    z = 0 en 2D) + visibilidad de las 12 articulaciones."""
    lm = np.asarray(lm, dtype=float)
    return np.concatenate([[feats[k] for k in FEATURES[exercise]], lm[JOINTS, :3].ravel(), lm[JOINTS, 3]])


def pad_window(seq, length):
    """Rellena una ventana corta repitiendo el último cuadro (la MLP necesita largo fijo)."""
    seq = np.asarray(seq, dtype=np.float32)
    if len(seq) >= length:
        return seq[:length]
    return np.concatenate([seq, np.repeat(seq[-1:], length - len(seq), axis=0)])
