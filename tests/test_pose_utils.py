"""Pruebas de pose_utils SIN necesidad del modelo ni de internet (se simula el detector)."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

pytest.importorskip("mediapipe")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pose_utils  # noqa: E402


def _fake_landmarks(vis=0.9):
    return [NS(x=0.5, y=0.25, z=0.1, visibility=vis) for _ in range(33)]


class FakeLandmarker:
    """Imita a PoseLandmarker: registra los timestamps y devuelve una persona (o nadie)."""
    instances = []

    def __init__(self, person=True):
        self.person, self.timestamps, self.closed = person, [], False
        FakeLandmarker.instances.append(self)

    def detect_for_video(self, image, ts):
        self.timestamps.append(ts)
        return NS(pose_landmarks=[_fake_landmarks()] if self.person else [])

    def close(self):
        self.closed = True


@pytest.fixture
def fake_env(monkeypatch):
    FakeLandmarker.instances = []
    monkeypatch.setattr(pose_utils, "ensure_model", lambda c=1: Path("modelo_falso.task"))
    monkeypatch.setattr(pose_utils, "_create_landmarker", lambda p: FakeLandmarker())


def test_landmarks_to_array_escala_a_pixeles():
    arr = pose_utils.landmarks_to_array(_fake_landmarks(), 200, 100)
    assert arr.shape == (33, 4)
    assert np.allclose(arr[0], [100.0, 25.0, 0.1, 0.9])


def test_visibilidad_none_cuenta_como_cero():
    lms = [NS(x=0.1, y=0.1, z=0.0, visibility=None)] * 33
    assert pose_utils.landmarks_to_array(lms, 10, 10)[:, 3].max() == 0.0


def test_process_devuelve_arreglo_y_none(fake_env):
    ext = pose_utils.PoseExtractor()
    frame = np.zeros((100, 200, 3), np.uint8)
    lm = ext.process(frame)
    assert lm.shape == (33, 4) and lm[0, 0] == pytest.approx(100.0)
    ext._landmarker.person = False
    assert ext.process(frame) is None
    assert ext.last_landmarks is None


def test_timestamps_crecen_y_new_video_reinicia(fake_env):
    ext = pose_utils.PoseExtractor()
    frame = np.zeros((50, 50, 3), np.uint8)
    for _ in range(5):
        ext.process(frame)
    ts = ext._landmarker.timestamps
    assert ts == sorted(ts) and len(set(ts)) == 5          # estrictamente crecientes
    primero = ext._landmarker
    ext.new_video()
    assert primero.closed                                   # cerró el detector anterior
    assert ext._landmarker is not primero
    ext.process(frame)
    assert ext._landmarker.timestamps == [pose_utils.FRAME_MS]   # el nuevo empieza de cero


def test_draw_pinta_solo_si_hay_persona(fake_env):
    ext = pose_utils.PoseExtractor()
    frame = np.zeros((100, 200, 3), np.uint8)
    ext.draw(frame)
    assert frame.sum() == 0                                 # sin proceso previo no dibuja nada
    ext.process(frame)
    ext.draw(frame)
    assert frame.sum() > 0


def test_close_cierra_detector(fake_env):
    ext = pose_utils.PoseExtractor()
    det = ext._landmarker
    ext.close()
    assert det.closed and ext._landmarker is None


def test_ensure_model_no_descarga_si_ya_existe(tmp_path, monkeypatch):
    monkeypatch.setattr(pose_utils, "MODELS_DIR", tmp_path)
    (tmp_path / "pose_landmarker_full.task").write_bytes(b"x")
    monkeypatch.setattr(pose_utils.urllib.request, "urlretrieve",
                        lambda *a, **k: pytest.fail("no debía descargar"))
    assert pose_utils.ensure_model(1) == tmp_path / "pose_landmarker_full.task"


def test_ensure_model_descarga_y_limpia_si_falla(tmp_path, monkeypatch):
    monkeypatch.setattr(pose_utils, "MODELS_DIR", tmp_path)

    def ok(url, dest):
        assert "pose_landmarker_lite" in url
        Path(dest).write_bytes(b"modelo")
    monkeypatch.setattr(pose_utils.urllib.request, "urlretrieve", ok)
    p = pose_utils.ensure_model(0)
    assert p.read_bytes() == b"modelo" and not list(tmp_path.glob("*.part"))

    def falla(url, dest):
        Path(dest).write_bytes(b"incompleto")
        raise OSError("sin internet")
    monkeypatch.setattr(pose_utils.urllib.request, "urlretrieve", falla)
    with pytest.raises(SystemExit) as e:
        pose_utils.ensure_model(2)
    assert "Bájalo a mano" in str(e.value) and "heavy" in str(e.value)
    assert not list(tmp_path.glob("*heavy*"))               # no deja archivos a medias


def test_model_complexity_invalido():
    with pytest.raises(ValueError):
        pose_utils.ensure_model(7)
