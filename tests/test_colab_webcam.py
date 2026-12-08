"""colab_webcam.py con un navegador simulado (sin Colab, sin cámara, sin modelo de MediaPipe)."""
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("mediapipe")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import colab_webcam  # noqa: E402
import pose_utils  # noqa: E402
import predict_realtime  # noqa: E402
from test_extract_features import FakeLandmarker  # noqa: E402


def test_webcam_demo_con_navegador_simulado(tmp_path, monkeypatch):
    llamadas, mostrados = [], []
    _, buf = cv2.imencode(".jpg", np.full((48, 64, 3), 128, np.uint8))
    cuadro = "data:image/jpeg;base64," + __import__("base64").b64encode(buf.tobytes()).decode()

    def eval_js(code):
        llamadas.append(code)
        if code.startswith("ejFrame"):
            prev = code.split('"')[1]
            if prev:
                mostrados.append(prev)
            return cuadro if len(llamadas) <= 40 else ""     # 40 cuadros y luego "Detener"
        return None

    fake = types.ModuleType("google.colab.output")
    fake.eval_js = eval_js
    monkeypatch.setitem(sys.modules, "google", types.ModuleType("google"))
    monkeypatch.setitem(sys.modules, "google.colab", types.ModuleType("google.colab"))
    monkeypatch.setitem(sys.modules, "google.colab.output", fake)
    monkeypatch.setattr(pose_utils, "ensure_model", lambda c=1: Path("falso.task"))
    monkeypatch.setattr(pose_utils, "_create_landmarker", lambda p: FakeLandmarker())
    monkeypatch.setattr(predict_realtime, "PoseExtractor", pose_utils.PoseExtractor)
    import IPython.display
    monkeypatch.setattr(IPython.display, "display", lambda *a, **k: None)

    out = tmp_path / "demo.mp4"
    colab_webcam.webcam_demo("plancha", model="no_existe.keras", errores="no_existe.keras", segundos=30, guardar=str(out))
    assert len(mostrados) >= 39                      # cada cuadro procesado vuelve al navegador
    assert colab_webcam._decode(mostrados[-1]).shape == (48, 64, 3)
    assert out.exists() and out.stat().st_size > 0
    assert any("ejStop" in c for c in llamadas)      # se apaga la cámara al final


def test_espera_a_la_camara_y_avisa_si_manda_negro(monkeypatch, capsys):
    _, buf = cv2.imencode(".jpg", np.zeros((48, 64, 3), np.uint8))
    negro = "data:image/jpeg;base64," + __import__("base64").b64encode(buf.tobytes()).decode()
    n = {"i": 0}

    def eval_js(code):
        if code.startswith("ejFrame"):
            n["i"] += 1
            return "esperando" if n["i"] <= 3 else (negro if n["i"] <= 40 else "")
        return None

    fake = types.ModuleType("google.colab.output")
    fake.eval_js = eval_js
    monkeypatch.setitem(sys.modules, "google", types.ModuleType("google"))
    monkeypatch.setitem(sys.modules, "google.colab", types.ModuleType("google.colab"))
    monkeypatch.setitem(sys.modules, "google.colab.output", fake)
    monkeypatch.setattr(pose_utils, "ensure_model", lambda c=1: Path("falso.task"))
    monkeypatch.setattr(pose_utils, "_create_landmarker", lambda p: FakeLandmarker())
    monkeypatch.setattr(predict_realtime, "PoseExtractor", pose_utils.PoseExtractor)
    import IPython.display
    monkeypatch.setattr(IPython.display, "display", lambda *a, **k: None)
    colab_webcam.webcam_demo("plancha", model="no_existe.keras", errores="no_existe.keras", segundos=30)
    assert "NEGRA" in capsys.readouterr().out
