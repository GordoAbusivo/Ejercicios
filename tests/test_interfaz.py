"""Contador de repeticiones / tiempo de plancha y panel de la demo."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from interfaz import Repeticiones, panel, texto_error  # noqa: E402


def _rep(r, t0, angulos, p, err=None):
    for k, a in enumerate(angulos):
        r.update(t0 + k / 15, {"angulo_codo": a, "angulo_rodilla": a}, p, err)


def test_cuenta_lagartijas_buenas_y_malas():
    r = Repeticiones("lagartija")
    baja_sube = list(np.linspace(175, 90, 15)) + list(np.linspace(90, 175, 15))
    _rep(r, 0, baja_sube, 0.9)
    _rep(r, 2, baja_sube, 0.2, "cadera_caida")
    _rep(r, 4, list(np.linspace(175, 135, 10)) + list(np.linspace(135, 175, 10)), 0.3, "no_baja")  # media lagartija
    assert (r.total, r.buenas) == (3, 1)
    assert r.ultima == (False, "no_baja")
    assert "Baja mas el pecho" in r.lineas()[1][0]


def test_temblor_no_cuenta_repeticiones():
    r = Repeticiones("sentadilla")
    _rep(r, 0, 170 + np.random.default_rng(0).normal(0, 3, 90), 0.9)
    assert r.total == 0


def test_tiempo_de_plancha():
    r = Repeticiones("plancha")
    for k in range(150):                     # 10 s a 15 fps: 6 s bien y 4 s mal
        r.update(k / 15, {}, 0.9 if k <= 90 else 0.2, None)
    assert abs(r.t_total - 149 / 15) < 0.1 and abs(r.t_bien - 90 / 15) < 0.1
    assert "00:06" in r.lineas()[0][0]


def test_panel_y_textos():
    f = np.full((240, 320, 3), 200, np.uint8)
    panel(f, [("LAGARTIJA", (255, 255, 255), 0.75), ("MAL HECHO 30%", (0, 0, 255), 1.0)])
    assert f[10, 10].mean() < 100                     # recuadro oscuro
    assert texto_error("plancha", "cadera_alta").startswith("Baja la cadera")
    assert texto_error("lagartija", "correcta") == ""
