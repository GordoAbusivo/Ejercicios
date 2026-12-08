"""Pruebas de features.py con esqueletos 3D sintéticos (coordenadas world: y hacia abajo)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from features import (FEATURES, UP, angle,  # noqa: E402
                      frame_features, hip_deviation)

L, R = 0, 1
IDX = {  # (izq, der)
    "hombro": (11, 12), "codo": (13, 14), "muneca": (15, 16), "cadera": (23, 24),
    "rodilla": (25, 26), "tobillo": (27, 28), "talon": (29, 30), "punta": (31, 32),
}


def _girar(v, grados):
    """Gira un vector alrededor del eje vertical (como mover la cámara alrededor de la persona)."""
    t = np.radians(grados)
    rot = np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])
    return rot @ np.asarray(v, dtype=float)


def _skeleton(puntos, grados=0.0, vis=1.0):
    """puntos: dict nombre -> (pos_izq, pos_der) en un marco donde el cuerpo mira hacia +x."""
    lm = np.zeros((33, 4))
    lm[:, 3] = vis
    for nombre, (iz, de) in puntos.items():
        lm[IDX[nombre][L], :3] = _girar(iz, grados)
        lm[IDX[nombre][R], :3] = _girar(de, grados)
    return lm


def _plancha(altura_cadera=0.0, grados=0.0):
    """Plancha sobre antebrazos, cuerpo a lo largo de x. altura_cadera >0 = cadera alta."""
    lat = np.array([0, 0, 0.2])
    base = {
        "hombro": np.array([0.0, 0.0, 0.0]),
        "codo": np.array([0.0, 0.3, 0.0]),          # codo debajo del hombro (y hacia abajo)
        "muneca": np.array([-0.3, 0.3, 0.0]),       # antebrazo hacia delante, en el piso
        "cadera": np.array([0.8, 0.0, 0.0]) + altura_cadera * UP,
        "rodilla": np.array([1.2, 0.0, 0.0]),
        "tobillo": np.array([1.6, 0.0, 0.0]),
        "talon": np.array([1.65, 0.0, 0.0]),
        "punta": np.array([1.6, 0.1, 0.0]),
    }
    return _skeleton({k: (v + lat, v - lat) for k, v in base.items()}, grados)


def _sentadilla(baja=False, rodillas_adentro=False, rodilla_adelante=0.0, grados=0.0):
    """Persona de pie mirando a +x (y hacia abajo). baja=True: cadera por debajo de la rodilla."""
    puntos = {}
    for lado, s in ((L, 1), (R, -1)):
        z = 0.15 * s
        tob = np.array([0.0, 0.9, z])
        rod = np.array([rodilla_adelante, 0.5, z * (0.4 if rodillas_adentro else 1.0)])
        cad = np.array([-0.35, 0.55, z]) if baja else np.array([0.0, 0.1, z])
        hom = cad + np.array([0.1, -0.5, 0.0])
        puntos.setdefault("tobillo", [None, None])[lado] = tob
        puntos.setdefault("rodilla", [None, None])[lado] = rod
        puntos.setdefault("cadera", [None, None])[lado] = cad
        puntos.setdefault("hombro", [None, None])[lado] = hom
        puntos.setdefault("codo", [None, None])[lado] = hom + np.array([0.2, 0.1, 0])
        puntos.setdefault("muneca", [None, None])[lado] = hom + np.array([0.4, 0.1, 0])
        puntos.setdefault("talon", [None, None])[lado] = tob + np.array([-0.05, 0.05, 0])
        puntos.setdefault("punta", [None, None])[lado] = tob + np.array([0.2, 0.05, 0])
    return _skeleton({k: tuple(v) for k, v in puntos.items()}, grados)


# --- básicos ---------------------------------------------------------------

def test_angle_recto_y_linea():
    assert abs(angle([1, 0, 0], [0, 0, 0], [0, 1, 0]) - 90) < 1e-6
    assert abs(angle([-1, 0], [0, 0], [1, 0]) - 180) < 1e-2


def test_cadera_alta_y_caida():
    s, a = np.zeros(3), np.array([1.0, 0, 0])
    assert hip_deviation(s, np.array([0.5, 0, 0]) + 0.1 * UP, a) > 0    # arriba
    assert hip_deviation(s, np.array([0.5, 0, 0]) - 0.1 * UP, a) < 0    # abajo
    assert abs(hip_deviation(s, np.array([0.5, 0, 0]), a)) < 1e-9
    # cadera desviada de lado (no arriba ni abajo) no cuenta como alta/caída
    assert abs(hip_deviation(s, np.array([0.5, 0, 0.1]), a)) < 1e-9


def test_columnas_en_orden():
    for ex in FEATURES:
        f, _ = frame_features(_plancha() if ex != "sentadilla" else _sentadilla(), ex)
        assert list(f) == FEATURES[ex]


# --- plancha ---------------------------------------------------------------

def test_plancha_recta():
    f, vis = frame_features(_plancha(), "plancha")
    assert f["angulo_cuerpo"] > 179 and abs(f["desv_cadera"]) < 1e-6 and vis == 1.0
    assert 85 < f["angulo_codo"] < 95   # plancha sobre antebrazos


def test_plancha_cadera_alta_y_caida():
    alta, _ = frame_features(_plancha(+0.15), "plancha")
    caida, _ = frame_features(_plancha(-0.15), "plancha")
    assert alta["desv_cadera"] > 0.05 and caida["desv_cadera"] < -0.05
    assert alta["angulo_cuerpo"] < 165 and caida["angulo_cuerpo"] < 165


@pytest.mark.parametrize("grados", [30, 60, 90, 135, 180])
def test_plancha_igual_de_frente_que_de_perfil(grados):
    """Lo importante del cambio a 3D: girar la cámara no cambia los features."""
    for h in (0.0, 0.15, -0.15):
        perfil, _ = frame_features(_plancha(h, 0), "plancha")
        otra, _ = frame_features(_plancha(h, grados), "plancha")
        for k in perfil:
            assert otra[k] == pytest.approx(perfil[k], abs=1e-6), (k, grados, h)


def test_lado_poco_visible_pesa_menos():
    lm = _plancha()
    lm[[11, 13, 15, 23, 27], 3] = 0.0          # lado izquierdo invisible...
    lm[23, :3] += 0.3 * UP                      # ...y con la cadera mal estimada
    f, vis = frame_features(lm, "plancha")
    assert abs(f["desv_cadera"]) < 1e-6         # manda el lado derecho
    assert vis == 1.0                           # cada articulación se ve por algún lado


# --- sentadilla ------------------------------------------------------------

def test_sentadilla_profundidad():
    pie, _ = frame_features(_sentadilla(baja=False), "sentadilla")
    abajo, _ = frame_features(_sentadilla(baja=True), "sentadilla")
    assert pie["profundidad"] < 0 < abajo["profundidad"]
    assert pie["angulo_rodilla"] > abajo["angulo_rodilla"]
    assert pie["inclinacion_torso"] < 20


def test_sentadilla_rodillas_adentro_y_adelante():
    normal, _ = frame_features(_sentadilla(), "sentadilla")
    adentro, _ = frame_features(_sentadilla(rodillas_adentro=True), "sentadilla")
    adelante, _ = frame_features(_sentadilla(rodilla_adelante=0.4), "sentadilla")
    assert normal["apertura_rodillas"] == pytest.approx(1.0)
    assert adentro["apertura_rodillas"] < 0.6
    assert adelante["rodilla_adelante"] > normal["rodilla_adelante"] + 0.3


@pytest.mark.parametrize("grados", [45, 90, 180])
def test_sentadilla_igual_de_frente_que_de_perfil(grados):
    for kw in ({}, {"baja": True}, {"rodillas_adentro": True}, {"rodilla_adelante": 0.4}):
        a, _ = frame_features(_sentadilla(**kw), "sentadilla")
        b, _ = frame_features(_sentadilla(grados=grados, **kw), "sentadilla")
        for k in a:
            assert b[k] == pytest.approx(a[k], abs=1e-6), (k, grados, kw)


def test_ejercicio_desconocido():
    with pytest.raises(ValueError):
        frame_features(_plancha(), "burpee")


def test_puntos_lado_2d():
    """2D de lado: misma postura mirando a la izquierda o a la derecha, cerca o lejos -> mismos puntos."""
    from features import puntos_lado
    base = _plancha(+0.1)
    img = base.copy()
    img[:, :2] = 300 + 200 * base[:, :2]          # en píxeles
    img[0, 0] = img[7, 0] + 30                    # nariz delante de las orejas (mira a +x)
    img[8, 0] = img[7, 0]
    a = puntos_lado(img)
    lejos = img.copy(); lejos[:, :2] = 100 + 0.5 * (img[:, :2] - 300)   # más lejos de la cámara
    izq = img.copy(); izq[:, 0] = 600 - img[:, 0]                       # grabado mirando a la izquierda
    for otro in (lejos, izq):
        assert np.allclose(puntos_lado(otro)[:, :2], a[:, :2], atol=1e-6)
    assert np.all(a[:, 2] == 0)
    assert abs(np.linalg.norm((a[11, :2] + a[12, :2]) / 2) - 1) < 1e-6   # torso = 1
    f2, _ = frame_features(a, "plancha")
    f3, _ = frame_features(base, "plancha")
    assert abs(f2["desv_cadera"] - f3["desv_cadera"]) < 1e-6 and f2["desv_cadera"] > 0   # cadera alta
