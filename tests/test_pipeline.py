"""Prueba de punta a punta SIN videos ni modelo de MediaPipe.

Genera un features.csv sintético con el mismo formato que produce extract_features.py
y corre train.py encima. Sirve para comprobar que el entrenamiento funciona antes de
tener videos reales.
"""
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features import aggregate, aggregate_names  # noqa: E402


def _csv_sintetico(path, exercise="plancha", personas=("ana", "luis", "eva", "beto"), n=12):
    rng = np.random.default_rng(0)
    rows = []
    for p in personas:
        for label in (0, 1):
            for k in range(n):
                cuerpo = 178 if label else 150          # incorrecta = cuerpo menos recto
                seq = np.column_stack([
                    rng.normal(cuerpo, 3, 30),           # angulo_cuerpo
                    rng.normal(0 if label else -0.1, 0.02, 30),  # desv_cadera
                    rng.normal(90, 5, 30),               # angulo_codo
                ])
                row = dict(ejercicio=exercise, label=label,
                           tipo_error="" if label else "cadera_caida",
                           sujeto=p, video=f"{p}_{k:03d}.mp4", ventana=0)
                row.update(aggregate(seq, exercise))
                rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)


def test_train_con_csv_sintetico(tmp_path):
    csv = tmp_path / "features.csv"
    _csv_sintetico(csv)
    out = tmp_path / "models"
    r = subprocess.run(
        [sys.executable, str(ROOT / "src" / "train.py"), "--exercise", "plancha",
         "--csv", str(csv), "--out", str(out)],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert r.returncode == 0, r.stderr
    assert "PERSONA" in r.stdout                    # usó validación por persona
    bundle = joblib.load(out / "plancha_rf.joblib")
    assert bundle["columns"] == aggregate_names("plancha")
    X = pd.read_csv(csv)[bundle["columns"]]
    assert (bundle["model"].predict(X) == pd.read_csv(csv).label).mean() > 0.9
