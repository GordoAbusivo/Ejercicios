"""train_mlp.py con secuencias sintéticas hechas con esqueletos 3D (se salta sin TensorFlow)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("tensorflow")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
from features import FEATURES, frame_features, frame_vector, sequence_names  # noqa: E402
from test_features import _plancha  # noqa: E402


def _npz(path, n=40):
    """Planchas de personas de distinto tamaño y ángulo de cámara; la clase es la altura de la cadera."""
    rng = np.random.default_rng(0)
    X, lab, err, suj, vid = [], [], [], [], []
    for clase, h, label in (("", 0.0, 1), ("cadera_alta", 0.12, 0), ("cadera_caida", -0.12, 0)):
        for k in range(n):
            escala, grados = rng.uniform(0.8, 1.25), rng.uniform(0, 90)
            w = []
            for t in range(30):
                lm = _plancha(h * (t / 29) + rng.normal(0, 0.01), grados)
                lm[:, :3] *= escala
                f, _ = frame_features(lm, "plancha")
                w.append(frame_vector(lm, f, "plancha"))
            X.append(np.array(w, dtype="float32")); lab.append(label); err.append(clase)
            suj.append(f"q{clase}{k}"); vid.append(f"q{clase}{k}_001.mp4")
    np.savez_compressed(path, plancha_X=np.stack(X), plancha_label=np.array(lab), plancha_tipo_error=np.array(err),
                        plancha_sujeto=np.array(suj), plancha_video=np.array(vid))


def _run(tmp_path, *extra):
    npz = tmp_path / "s.npz"
    if not npz.exists():
        _npz(npz)
    r = subprocess.run([sys.executable, str(ROOT / "src" / "train_mlp.py"), "--npz", str(npz),
                        "--exercise", "plancha", "--epochs", "30", "--folds", "3",
                        "--out-models", str(tmp_path / "m"), "--out-results", str(tmp_path / "r"), *extra],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stdout


def test_mlp_vectores(tmp_path):
    out = _run(tmp_path)
    assert "MLP (vectores MediaPipe)" in out
    t = pd.read_csv(tmp_path / "r" / "comparacion_label.csv")
    assert t[t.modelo == "mlp_vectores"].f1_macro.iloc[0] > 0.8
    meta = json.loads((tmp_path / "m" / "plancha_mlp.json").read_text())
    assert meta["inputs"] == sequence_names("plancha") and meta["classes"] == ["correcta", "incorrecta"]


def test_mlp_angulos_y_errores(tmp_path):
    _run(tmp_path, "--entrada", "angulos", "--epochs", "10")
    assert json.loads((tmp_path / "m" / "plancha_mlp_angulos.json").read_text())["inputs"] == FEATURES["plancha"]
    _run(tmp_path, "--target", "tipo_error", "--epochs", "10")
    assert json.loads((tmp_path / "m" / "plancha_mlp_errores.json").read_text())["classes"] == \
        ["cadera_alta", "cadera_caida", "correcta"]


def test_normaliza_cuerpo_quita_el_tamano():
    from mlp_layers import NormalizaCuerpo, espejo
    lm = _plancha(0.1)
    f, _ = frame_features(lm, "plancha")
    a = frame_vector(lm, f, "plancha")
    lm2 = lm.copy(); lm2[:, :3] *= 1.7                       # misma postura, persona más grande
    b = frame_vector(lm2, f, "plancha")
    capa = NormalizaCuerpo(3)
    na = np.asarray(capa(np.array([[a]], dtype="float32")))
    nb = np.asarray(capa(np.array([[b]], dtype="float32")))
    assert np.allclose(na, nb, atol=1e-5)
    # espejo dos veces = original
    X = np.array([[a]], dtype="float32")
    assert np.allclose(espejo(espejo(X, 3), 3), X)


def test_demo_con_la_mlp(tmp_path, monkeypatch, capsys):
    import predict_realtime as pr
    import pose_utils
    from test_extract_features import FakeLandmarker, _video

    _run(tmp_path, "--epochs", "3")
    monkeypatch.setattr(pose_utils, "ensure_model", lambda c=1: Path("falso.task"))
    monkeypatch.setattr(pose_utils, "_create_landmarker", lambda p: FakeLandmarker())
    monkeypatch.setattr(pr, "PoseExtractor", pose_utils.PoseExtractor)
    vid = tmp_path / "v.mp4"
    _video(vid, frames=60)
    demo = pr.Demo("plancha", str(tmp_path / "m" / "plancha_mlp.keras"), step=1)
    import cv2
    cap = cv2.VideoCapture(str(vid))
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        demo.process(fr)
    assert len(demo.probs) > 0 and 0 <= demo.probs[-1] <= 1
    assert "MLP" in demo.model_name
