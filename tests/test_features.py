import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from features import aggregate, aggregate_names, angle, frame_features, hip_deviation


def test_angle_recto():
    assert abs(angle([1, 0], [0, 0], [0, 1]) - 90) < 1e-6


def test_angle_linea():
    assert abs(angle([-1, 0], [0, 0], [1, 0]) - 180) < 1e-2


def test_cadera_alta_y_caida():
    s, a = np.array([0.0, 0.0]), np.array([10.0, 0.0])
    assert hip_deviation(s, np.array([5.0, -1.0]), a) > 0   # arriba (y menor)
    assert hip_deviation(s, np.array([5.0, 1.0]), a) < 0    # abajo
    assert abs(hip_deviation(s, np.array([5.0, 0.0]), a)) < 1e-6


def _plancha_recta():
    lm = np.zeros((33, 4))
    lm[:, 3] = 1.0
    for hombro, codo, muneca, cadera, rodilla, tobillo in [(11, 13, 15, 23, 25, 27), (12, 14, 16, 24, 26, 28)]:
        lm[hombro, :2] = (0, 0)
        lm[codo, :2] = (0, 10)
        lm[muneca, :2] = (10, 10)
        lm[cadera, :2] = (50, 0)
        lm[rodilla, :2] = (75, 0)
        lm[tobillo, :2] = (100, 0)
    return lm


def test_plancha_recta():
    f, vis = frame_features(_plancha_recta(), "plancha")
    assert f["angulo_cuerpo"] > 175 and abs(f["desv_cadera"]) < 1e-6 and vis == 1.0


def test_aggregate_columnas():
    seq = np.random.rand(30, 3)
    assert list(aggregate(seq, "lagartija")) == aggregate_names("lagartija")
