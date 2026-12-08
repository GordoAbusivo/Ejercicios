"""Pruebas de extract_features.py SIN modelo de MediaPipe (se simula el detector)."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("mediapipe")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import extract_features as ef  # noqa: E402
import pose_utils  # noqa: E402
from test_features import _plancha  # noqa: E402


def test_nombres_de_carpeta_del_drive():
    assert ef.exercise_of("Lagartijas") == "lagartija"
    assert ef.exercise_of("Sentadillas") == "sentadilla"
    assert ef.exercise_of("Plancha") == "plancha"
    assert ef.exercise_of("burpees") is None


def test_etiquetas():
    assert ef.label_of("correcta") == (1, "")
    assert ef.label_of("incorrecta_cadera_alta") == (0, "cadera_alta")
    assert ef.label_of("Incorrecta_Cadera_Caida") == (0, "cadera_caida")
    assert ef.label_of("incorrecta") == (0, "")
    assert ef.label_of("quecholac_miguel") is None


def _video(path, frames=40):
    """Video de prueba; el color depende del nombre para que dos videos no sean idénticos."""
    path.parent.mkdir(parents=True, exist_ok=True)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
    tono = sum(map(ord, str(path))) % 200
    for i in range(frames):
        w.write(np.full((48, 64, 3), (tono + i) % 256, np.uint8))
    w.release()


def _a_landmarks(arr):
    return [NS(x=float(a[0]), y=float(a[1]), z=float(a[2]), visibility=float(a[3])) for a in arr]


class FakeLandmarker:
    """Devuelve siempre una plancha recta: en 3D (world) y su proyección de lado en la imagen."""

    def __init__(self):
        p = _plancha()
        world = _a_landmarks(p)
        img = [NS(x=0.5 + 0.3 * a[0], y=0.5 + 0.3 * a[1], z=0.0, visibility=float(a[3])) for a in p]
        self.res = NS(pose_landmarks=[img], pose_world_landmarks=[world])

    def detect_for_video(self, image, ts):
        return self.res

    def close(self):
        pass


@pytest.fixture
def fake_env(monkeypatch):
    monkeypatch.setattr(pose_utils, "ensure_model", lambda c=1: Path("falso.task"))
    monkeypatch.setattr(pose_utils, "_create_landmarker", lambda p: FakeLandmarker())


def test_estructura_del_drive_y_carpetas_ignoradas(tmp_path, fake_env, monkeypatch, capsys):
    raw = tmp_path / "raw"
    _video(raw / "Plancha" / "correcta" / "qevd9b4a8f_001.mp4")
    _video(raw / "Plancha" / "incorrecta_cadera_alta" / "qevd7be5a9_001.mp4")
    _video(raw / "Plancha" / "quecholac_miguel" / "miguel_001.mp4")   # sin clasificar
    (raw / "Plancha" / "notas.txt").write_text("no es video")
    out = tmp_path / "muestras.csv"

    monkeypatch.setattr(sys, "argv", ["x", "--raw", str(raw), "--out", str(out)])
    ef.main()

    salida = capsys.readouterr().out
    assert "ignorada" in salida and "quecholac_miguel" in salida
    df = pd.read_csv(out)
    assert set(df.video) == {"correcta/qevd9b4a8f_001.mp4", "incorrecta_cadera_alta/qevd7be5a9_001.mp4"}
    assert set(df.ejercicio) == {"plancha"}
    assert df.loc[df.label == 0, "tipo_error"].unique().tolist() == ["cadera_alta"]
    X = np.load(tmp_path / "secuencias.npz")["plancha_X"]
    assert X.shape[0] == len(df) and X.shape[2] == 3 + 36 + 12  # ángulos + 12 articulaciones x 3 + visibilidad
    assert X[:, :, 0].min() > 179 and abs(X[:, :, 1]).max() < 1e-6   # plancha recta
    assert str(np.load(tmp_path / "secuencias.npz")["coords"]) == "2d"
    assert abs(X[:, :, 3 + 2::3][:, :, :12]).max() == 0                # en 2D no hay z


def test_filtro_por_ejercicio(tmp_path):
    raw = tmp_path / "raw"
    _video(raw / "Plancha" / "correcta" / "a_001.mp4", frames=2)
    _video(raw / "Sentadillas" / "correcta" / "b_001.mp4", frames=2)
    jobs, _ = ef.find_videos(raw, only="sentadilla")
    assert [j[0] for j in jobs] == ["sentadilla"]


def test_checkpoint_continua_si_se_corta(tmp_path, fake_env, monkeypatch, capsys):
    raw, ckpt, out = tmp_path / "raw", tmp_path / "ckpt", tmp_path / "f.csv"
    for i in range(6):
        _video(raw / "Plancha" / ("correcta" if i % 2 else "incorrecta_cadera_caida") / f"q{i}_001.mp4")

    # 1a corrida: se "corta" después del 4o video
    real, llamadas = ef.rows_for_video, []

    def se_corta(job, extractor):
        if len(llamadas) == 4:
            raise KeyboardInterrupt
        llamadas.append(job[3].name)
        return real(job, extractor)

    monkeypatch.setattr(ef, "rows_for_video", se_corta)
    monkeypatch.setattr(sys, "argv", ["x", "--raw", str(raw), "--out", str(out), "--checkpoint", str(ckpt)])
    with pytest.raises(KeyboardInterrupt):
        ef.main()
    assert len(list(ckpt.glob("*.pkl"))) == 4 and not out.exists()

    # 2a corrida: solo procesa los 2 que faltan y el CSV sale completo
    llamadas.clear()
    monkeypatch.setattr(ef, "rows_for_video", lambda job, e: (llamadas.append(job[3].name), real(job, e))[1])
    ef.main()
    assert len(llamadas) == 2
    assert "4 videos ya procesados" in capsys.readouterr().out
    df = pd.read_csv(out)
    assert df.video.nunique() == 6
    assert np.load(tmp_path / "f_secuencias.npz")["plancha_X"].shape[0] == len(df)

    # 3a corrida: nada pendiente
    llamadas.clear()
    ef.main()
    assert llamadas == [] and pd.read_csv(out).video.nunique() == 6


def test_mismo_nombre_en_dos_clases_son_videos_distintos(tmp_path, monkeypatch):
    import extract_features as ef
    raw = tmp_path / "raw"
    _video(raw / "plancha" / "correcta" / "miguel_1.mp4")
    _video(raw / "plancha" / "incorrecta_cadera_alta" / "miguel_1.mp4")
    jobs, _ = ef.find_videos(raw)
    assert len(jobs) == 2


def test_videos_sin_extension_y_repetidos(tmp_path):
    import shutil
    import extract_features as ef
    raw = tmp_path / "raw"
    _video(raw / "lagartija" / "correcta" / "dardi_001.mp4")
    shutil.copy(raw / "lagartija" / "correcta" / "dardi_001.mp4", raw / "lagartija" / "correcta" / "dardi_002.mp4")
    _video(raw / "lagartija" / "correcta" / "tmp.mp4", frames=25)
    (raw / "lagartija" / "correcta" / "tmp.mp4").rename(raw / "lagartija" / "correcta" / "David")
    jobs, avisos = ef.find_videos(raw)
    assert sorted(j[3].name for j in jobs) == ["David", "dardi_001.mp4"]
    assert any("repetido" in a for a in avisos)
    assert ef.sujeto_de(raw / "x" / "David") == "david"


def test_nombre_de_la_persona():
    for nombre, persona in (("miguel_1.mp4", "miguel"), ("jose2", "jose"), ("emi (1)", "emi"), ("David", "david"),
                            ("dardi_001.mp4", "dardi"), ("emi", "emi"), ("123.mp4", "123")):
        assert ef.sujeto_de(Path(nombre)) == persona, nombre
