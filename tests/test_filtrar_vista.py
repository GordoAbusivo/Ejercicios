"""filtrar_vista.py: medir desde qué ángulo ve la cámara y acomodar videos externos."""
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import filtrar_vista as fv  # noqa: E402


def _imagen(yaw_grados, torso=200.0):
    """Persona de pie vista con la cámara girada `yaw_grados` (0 = de frente, 90 = de lado), en píxeles."""
    img = np.zeros((33, 4))
    img[:, 3] = 0.9
    c = np.cos(np.radians(yaw_grados))
    for izq, der, ancho, y in ((11, 12, 0.35, 100.0), (23, 24, 0.20, 100.0 + torso)):
        mitad = ancho / 0.5 * torso / 2 * c        # ancho real proporcional al torso de 0.5 m
        img[izq, :2] = (300 + mitad, y)
        img[der, :2] = (300 - mitad, y)
    return img


def test_angulo_de_la_camara():
    assert fv.vista(fv.grados(fv.separacion(_imagen(90)))) == "lado"
    assert fv.vista(fv.grados(fv.separacion(_imagen(0)))) == "frente"
    assert fv.vista(fv.grados(fv.separacion(_imagen(45)))) == "diagonal"
    g = [fv.grados(fv.separacion(_imagen(a))) for a in (0, 30, 60, 90)]
    assert g == sorted(g)                       # más girada la cámara -> más grados
    assert abs(g[-1] - 90) < 1 and g[0] < 10


def test_decidir():
    base = dict(deteccion=0.9, vis_cadera=0.8, grados=80.0)
    assert fv.decidir(base) == ("lado", True, "ok")
    assert fv.decidir({**base, "grados": 10.0})[1] is False
    assert fv.decidir({**base, "grados": 45.0})[1] is False
    assert fv.decidir({**base, "grados": 45.0}, aceptar_diagonal=True)[1] is True
    assert "cadera" in fv.decidir({**base, "vis_cadera": 0.2})[2]
    assert "detecta" in fv.decidir({**base, "deteccion": 0.1})[2]


def test_adivina_ejercicio_calidad_y_persona(tmp_path):
    casos = {
        "Push-up/Bad/S03_side_02.mp4": ("lagartija", "incorrecta", "ext03"),
        "bodyweight squat/good form/P12/clip.mp4": ("sentadilla", "correcta", "ext12"),
        "plank_incorrect_subject_7.mp4": ("plancha", "incorrecta", "ext07"),
        "Bicep Curl/Good/S01.mp4": (None, "correcta", "ext01"),
    }
    for rel, esperado in casos.items():
        assert fv.adivinar(tmp_path / rel, tmp_path) == esperado, rel


def test_lee_zip_con_zips_dentro(tmp_path):
    interno = tmp_path / "squat.zip"
    with zipfile.ZipFile(interno, "w") as z:
        z.writestr("good/S01_1.mp4", b"x")
    externo = tmp_path / "mendeley.zip"
    with zipfile.ZipFile(externo, "w") as z:
        z.write(interno, "squat.zip")
        z.writestr("Push-up/bad/S02_1.MP4", b"x")
        z.writestr("leeme.txt", b"x")
    _, vids = fv.listar_videos(externo)
    assert sorted(v.name for v in vids) == ["S01_1.mp4", "S02_1.MP4"]


class _FalsoMediaPipe:
    """Ve a la persona de lado si el video se llama *lado*, si no de frente."""
    def __init__(self, model=None):
        self.last_image, self._yaw = None, 0

    def new_video(self):
        pass

    def process(self, frame):
        self.last_image = _imagen(self._yaw)
        return np.zeros((33, 4))

    def close(self):
        pass


def test_copia_solo_los_de_lado(tmp_path, monkeypatch):
    import cv2
    import pose_utils
    src = tmp_path / "mendeley"
    for rel in ("Push-up/Bad/S01_lado.mp4", "Push-up/Good/S01_frente.mp4", "Squat/Good/S02_lado.mp4",
                "Bicep curl/Good/S02_lado.mp4"):
        p = src / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 15, (64, 48))
        for _ in range(20):
            w.write(np.zeros((48, 64, 3), np.uint8))
        w.release()

    falso = _FalsoMediaPipe()
    orig_medir = fv.medir_video
    monkeypatch.setattr(pose_utils, "PoseExtractor", lambda model=None: falso)

    def medir(path, ext, cuadros=40):
        falso._yaw = 90 if "lado" in path.name else 0
        return orig_medir(path, ext, cuadros)
    monkeypatch.setattr(fv, "medir_video", medir)
    dst, rep = tmp_path / "raw", tmp_path / "rep.csv"
    monkeypatch.setattr(sys, "argv", ["filtrar_vista.py", "--src", str(src), "--dst", str(dst),
                                      "--copiar", "--reporte", str(rep)])
    fv.main()
    copiados = sorted(str(p.relative_to(dst)) for p in dst.rglob("*.mp4"))
    assert copiados == ["lagartija/incorrecta/ext01_001.mp4", "sentadilla/correcta/ext02_001.mp4"]
    import pandas as pd
    r = pd.read_csv(rep)
    assert len(r) == 4 and r.sirve.sum() == 2
    assert set(r.vista) == {"lado", "frente"}
