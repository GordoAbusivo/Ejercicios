"""train_cnn.py con secuencias sintéticas (se salta si no está instalado TensorFlow)."""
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
from features import FEATURES, sequence_names  # noqa: E402


def _npz(path):
    """Plancha: la clase depende de cómo evoluciona la desviación de cadera en el tiempo."""
    rng = np.random.default_rng(0)
    D = len(sequence_names("plancha"))
    X, lab, err, suj, vid = [], [], [], [], []
    t = np.linspace(0, 1, 30)
    for clase, curva, label in (("", 0 * t, 1), ("cadera_alta", 0.15 * t, 0), ("cadera_caida", -0.15 * t, 0)):
        for k in range(60):
            for _ in range(3):
                w = rng.normal(0, 0.05, (30, D)).astype("float32")
                w[:, 3:] = rng.normal(0, 0.05, D - 3)   # coordenadas: quietas dentro de la ventana
                w[:, 1] += curva           # columna desv_cadera
                X.append(w); lab.append(label); err.append(clase)
                suj.append(f"q{clase}{k}"); vid.append(f"q{clase}{k}_001.mp4")
    np.savez_compressed(path, plancha_X=np.stack(X), plancha_label=np.array(lab), plancha_tipo_error=np.array(err),
                        plancha_sujeto=np.array(suj), plancha_video=np.array(vid))


def _run(tmp_path, *extra):
    npz = tmp_path / "s.npz"
    if not npz.exists():
        _npz(npz)
    r = subprocess.run([sys.executable, str(ROOT / "src" / "train_cnn.py"), "--npz", str(npz),
                        "--exercise", "plancha", "--epochs", "25", "--folds", "3",
                        "--out-models", str(tmp_path / "m"), "--out-results", str(tmp_path / "r"), *extra],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    return r.stdout


def test_cnn_entrena_guarda_y_entra_a_la_tabla(tmp_path):
    out = _run(tmp_path)
    assert "CNN 1D" in out and "por sujeto" in out
    tabla = pd.read_csv(tmp_path / "r" / "comparacion_label.csv")
    fila = tabla[tabla.modelo == "cnn"].iloc[0]
    assert fila.f1_macro > 0.8
    meta = json.loads((tmp_path / "m" / "plancha_cnn.json").read_text())
    assert meta["classes"] == ["correcta", "incorrecta"] and meta["inputs"] == FEATURES["plancha"]
    assert (tmp_path / "m" / "plancha_cnn.keras").exists()
    # correr otra vez reemplaza la fila, no la duplica
    _run(tmp_path)
    assert (pd.read_csv(tmp_path / "r" / "comparacion_label.csv").modelo == "cnn").sum() == 1


def test_cnn_entrada_completa(tmp_path):
    out = _run(tmp_path, "--entrada", "completa", "--epochs", "3")
    assert "CNN 1D + coordenadas" in out
    meta = json.loads((tmp_path / "m" / "plancha_cnn_completa.json").read_text())
    assert len(meta["inputs"]) == len(sequence_names("plancha")) == 39


def test_cnn_tipo_de_error(tmp_path):
    _run(tmp_path, "--target", "tipo_error")
    meta = json.loads((tmp_path / "m" / "plancha_cnn_errores.json").read_text())
    assert meta["classes"] == ["cadera_alta", "cadera_caida", "correcta"]


def test_demo_con_la_cnn(tmp_path, monkeypatch, capsys):
    """predict_realtime con modelos .keras sobre un video, sin ventana (MediaPipe simulado)."""
    import predict_realtime as pr
    import pose_utils
    from test_extract_features import FakeLandmarker, _video

    _run(tmp_path, "--epochs", "3")
    _run(tmp_path, "--epochs", "3", "--target", "tipo_error")
    monkeypatch.setattr(pose_utils, "ensure_model", lambda c=1: Path("falso.task"))
    monkeypatch.setattr(pose_utils, "_create_landmarker", lambda p: FakeLandmarker())
    monkeypatch.setattr(pr, "PoseExtractor", pose_utils.PoseExtractor)
    vid, out = tmp_path / "v.mp4", tmp_path / "demo.mp4"
    _video(vid, frames=90)
    monkeypatch.setattr(sys, "argv", ["x", "--exercise", "plancha", "--source", str(vid),
                                      "--model", str(tmp_path / "m" / "plancha_cnn.keras"),
                                      "--errores", str(tmp_path / "m" / "plancha_cnn_errores.keras"),
                                      "--save", str(out), "--no-window"])
    pr.main()
    assert "CNN 1D" in capsys.readouterr().out
    assert out.exists() and out.stat().st_size > 0
