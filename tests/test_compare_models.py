"""compare_models.py con un features.csv sintético (sin videos ni MediaPipe)."""
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features import aggregate  # noqa: E402
import predict_realtime  # noqa: E402


def _csv(path):
    """Plancha con 3 clases separables por la desviación de cadera; un clip = un sujeto (como QEVD)."""
    rng = np.random.default_rng(1)
    rows = []
    for clase, desv, label in (("", 0.0, 1), ("cadera_alta", 0.15, 0), ("cadera_caida", -0.15, 0)):
        for k in range(25):
            seq = np.column_stack([rng.normal(175 - 60 * abs(desv), 2, 30),
                                   rng.normal(desv, 0.02, 30), rng.normal(90, 4, 30)])
            for v in range(2):          # 2 ventanas por video
                row = dict(ejercicio="plancha", label=label, tipo_error=clase,
                           sujeto=f"qevd{clase}{k}", video=f"qevd{clase}{k}_001.mp4", ventana=v)
                row.update(aggregate(seq, "plancha"))
                rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)


def _run(tmp_path, *extra):
    csv = tmp_path / "f.csv"
    if not csv.exists():
        _csv(csv)
    r = subprocess.run([sys.executable, str(ROOT / "src" / "compare_models.py"), "--csv", str(csv),
                        "--out-models", str(tmp_path / "models"), "--out-results", str(tmp_path / "res"),
                        "--models", "logreg", "rf", "knn", "mlp", *extra],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_elige_y_guarda_el_mejor(tmp_path):
    out = _run(tmp_path)
    assert "mejor:" in out and "por sujeto" in out
    tabla = pd.read_csv(tmp_path / "res" / "comparacion_label.csv")
    assert set(tabla.modelo) == {"logreg", "rf", "knn", "mlp"} and tabla.elegido.sum() == 1
    assert tabla.f1_macro.max() > 0.9
    b = joblib.load(tmp_path / "models" / "plancha_mejor.joblib")
    assert b["classes"] == ["correcta", "incorrecta"] and b["model_name"]
    # la demo sabe leer la probabilidad de 'correcta'
    X = pd.read_csv(tmp_path / "f.csv")[b["columns"]]
    assert predict_realtime.prob_correcta(b, X.iloc[[0]]) > 0.5        # la fila 0 es correcta
    assert (tmp_path / "res" / "plancha_label_reporte.txt").exists()


def test_tipo_de_error(tmp_path):
    _run(tmp_path, "--target", "tipo_error")
    b = joblib.load(tmp_path / "models" / "plancha_errores.joblib")
    assert set(b["classes"]) == {"correcta", "cadera_alta", "cadera_caida"}


def test_demo_acepta_modelos_viejos_de_train(tmp_path):
    from sklearn.dummy import DummyClassifier
    m = DummyClassifier(strategy="prior").fit([[0], [1], [1]], [0, 1, 1])
    assert abs(predict_realtime.prob_correcta({"model": m}, [[0]]) - 2 / 3) < 1e-9
