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
    t = pd.read_csv(tmp_path / "r" / "resultados_label.csv")
    assert t[t.modelo == "mlp_vectores"].f1_macro.iloc[0] > 0.8
    meta = json.loads((tmp_path / "m" / "plancha_mlp.json").read_text())
    assert meta["inputs"] == sequence_names("plancha") and meta["classes"] == ["correcta", "incorrecta"]


def test_mlp_angulos_y_errores(tmp_path):
    _run(tmp_path, "--entrada", "angulos", "--epochs", "10")
    assert json.loads((tmp_path / "m" / "plancha_mlp_angulos.json").read_text())["inputs"] == FEATURES["plancha"]
    _run(tmp_path, "--target", "tipo_error", "--epochs", "10")
    assert json.loads((tmp_path / "m" / "plancha_mlp_errores.json").read_text())["classes"] == \
        ["cadera_alta", "cadera_caida"]          # solo los errores


def _vector(h=0.1, grados=0.0, escala=1.0):
    from test_features import _plancha
    lm = _plancha(h, grados)
    lm[:, :3] *= escala
    f, _ = frame_features(lm, "plancha")
    return frame_vector(lm, f, "plancha")


def test_vector_trae_visibilidad():
    v = _vector()
    assert len(v) == len(sequence_names("plancha")) == 3 + 36 + 12
    assert sequence_names("plancha")[-1] == "tobillo_der_vis" and v[-1] == 1.0


def test_normaliza_cuerpo_quita_tamano_y_angulo_de_camara():
    from mlp_layers import NormalizaCuerpo
    capa = NormalizaCuerpo(3)
    norm = lambda v: np.asarray(capa(np.array([[v]], dtype="float32")))[0, 0]
    base = norm(_vector())
    # misma postura con otra estatura y desde otros ángulos de cámara → mismo vector normalizado
    for escala, grados in ((1.7, 0), (1.0, 45), (0.8, 90), (1.3, 160)):
        assert np.allclose(norm(_vector(escala=escala, grados=grados)), base, atol=1e-4), (escala, grados)
    # pero una postura distinta sí cambia
    assert not np.allclose(norm(_vector(h=-0.1)), base, atol=1e-2)


def test_espejo_dos_veces_es_el_original():
    from mlp_layers import espejo
    X = np.array([[_vector()]], dtype="float32")
    X[..., -12:] = np.arange(12)                        # visibilidades distintas para ver que se cambian
    e = espejo(X, 3)
    assert e[0, 0, -12] == 1 and e[0, 0, -11] == 0      # izq <-> der
    assert np.allclose(espejo(e, 3), X)


def test_acepta_vectores_viejos_sin_visibilidad():
    from mlp_layers import NormalizaCuerpo, layout
    v = _vector()[:-12]
    assert layout(len(v), 3) is False
    out = np.asarray(NormalizaCuerpo(3)(np.array([[v]], dtype="float32")))
    assert out.shape == (1, 1, 39)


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
    n = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        demo.process(fr, n / 30)
        n += 1
    assert len(demo.probs) > 0 and 0 <= demo.probs[-1] <= 1
    assert "MLP" in demo.model_name


def test_valida_por_persona_con_dataset_propio(tmp_path):
    """Con videos <persona>_<n>.mp4 de 5 personas, la validación separa por persona."""
    npz = tmp_path / "p.npz"
    _npz(npz, n=10)
    d = dict(np.load(npz))
    personas = np.array(["ana", "beto", "carla", "dani", "eva"])
    d["plancha_sujeto"] = personas[np.arange(len(d["plancha_sujeto"])) % 5]
    np.savez_compressed(npz, **d)
    r = subprocess.run([sys.executable, str(ROOT / "src" / "train_mlp.py"), "--npz", str(npz), "--exercise", "plancha",
                        "--epochs", "5", "--out-models", str(tmp_path / "m"), "--out-results", str(tmp_path / "r")],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "separando por persona (5 personas distintas)" in r.stdout and "fold 5/5" in r.stdout


def test_mal_hechos_sin_tipo_solo_cuentan_para_bien_mal(tmp_path):
    """Videos de `incorrecta/` (sin tipo de error, p. ej. Mendeley) no deben volverse 'correcta'."""
    from train_mlp import load
    X = np.zeros((4, 30, 51), dtype="float32")
    p = tmp_path / "s.npz"
    np.savez_compressed(p, plancha_X=X, plancha_label=np.array([1, 0, 0, 0]),
                        plancha_tipo_error=np.array(["", "cadera_alta", "", ""]),
                        plancha_sujeto=np.array(["a", "a", "ext01", "ext02"]),
                        plancha_video=np.array(["a_1", "a_2", "ext01_1", "ext02_1"]))
    _, y, suj, _ = load(p, "plancha", "label", "vectores")
    assert list(y) == ["correcta", "incorrecta", "incorrecta", "incorrecta"]
    Xe, y, suj, _ = load(p, "plancha", "tipo_error", "vectores")
    assert list(y) == ["cadera_alta"] and list(suj) == ["a"] and len(Xe) == 1   # solo errores con tipo


def test_con_dos_personas_el_modelo_final_aprende_de_las_dos():
    """Con 1-2 personas el early stopping usa el final de cada video, no una persona completa."""
    from train_mlp import final_de_cada_video
    videos = np.array(["correcta/m_1.mp4"] * 20 + ["incorrecta_x/m_1.mp4"] * 20 + ["correcta/a_1.mp4"] * 20)
    tr, va = final_de_cada_video(videos)
    for v in np.unique(videos):
        idx = np.flatnonzero(videos == v)
        assert np.isin(idx, tr).sum() == 16 and np.isin(idx, va).sum() == 3   # 15 % al final, 1 de separación
    assert not set(tr) & set(va)


def test_espejo_2d_no_niega_x():
    from mlp_layers import espejo
    X = np.random.default_rng(0).normal(size=(2, 30, 3 + 36 + 12)).astype("float32")
    e = espejo(X, 3, negar_x=False)
    c, ce = X[..., 3:39].reshape(2, 30, 12, 3), e[..., 3:39].reshape(2, 30, 12, 3)
    assert np.allclose(ce[..., 0, :], c[..., 1, :]) and np.allclose(ce[..., 1, :], c[..., 0, :])


def test_ventana_por_tiempo_igual_a_15fps():
    """Con la cámara lenta (2 fps) o rápida (30 fps), la ventana cubre los mismos 2 s y se parece a la de 15 fps."""
    from predict_realtime import ventana_por_tiempo
    from config import WINDOW_FRAMES, TARGET_FPS
    f = lambda t: np.stack([np.sin(2 * np.pi * 0.5 * t), t], axis=1)     # una "lagartija" cada 2 s
    t15 = np.arange(0, 4, 1 / TARGET_FPS)
    ideal = f(t15)[-WINDOW_FRAMES:]
    for fps in (2, 5, 30):
        t = np.arange(0, 4 + 1e-9, 1 / fps)
        w = ventana_por_tiempo(t, f(t), t15[-1])
        assert w.shape == (WINDOW_FRAMES, 2)
        assert np.allclose(w[:, 1], ideal[:, 1], atol=1e-5)                 # mismos instantes
        assert np.abs(w[:, 0] - ideal[:, 0]).max() < (0.35 if fps == 2 else 0.1)


def test_demo_lenta_avisa_y_usa_2_segundos(tmp_path, monkeypatch):
    import predict_realtime as pr
    import pose_utils
    from test_extract_features import FakeLandmarker
    _run(tmp_path, "--epochs", "3")
    monkeypatch.setattr(pose_utils, "ensure_model", lambda c=1: Path("falso.task"))
    monkeypatch.setattr(pose_utils, "_create_landmarker", lambda p: FakeLandmarker())
    monkeypatch.setattr(pr, "PoseExtractor", pose_utils.PoseExtractor)
    demo = pr.Demo("plancha", str(tmp_path / "m" / "plancha_mlp.keras"))
    fr = np.zeros((48, 64, 3), np.uint8)
    for k in range(4):                         # 2 fps: a los 1.5 s todavía no hay resultado
        demo.process(fr.copy(), k * 0.5)
    assert len(demo.probs) == 0
    demo.process(fr.copy(), 2.0)               # ya hay 2 s -> primera predicción (con solo 5 cuadros)
    assert len(demo.probs) == 1
    for k in range(5, 10):
        demo.process(fr.copy(), k * 0.5)
    assert demo.fps < pr.FPS_MINIMO


def test_demo_cambia_de_ejercicio(tmp_path, monkeypatch):
    import predict_realtime as pr
    import pose_utils
    from test_extract_features import FakeLandmarker
    monkeypatch.setattr(pose_utils, "ensure_model", lambda c=1: Path("falso.task"))
    monkeypatch.setattr(pose_utils, "_create_landmarker", lambda p: FakeLandmarker())
    monkeypatch.setattr(pr, "PoseExtractor", pose_utils.PoseExtractor)
    demo = pr.Demo("plancha", model="no_existe.keras", errores="no_existe.keras")
    fr = np.zeros((240, 320, 3), np.uint8)
    demo.process(fr, 0.0)
    demo.cambiar_ejercicio("sentadilla")
    assert demo.exercise == "sentadilla" and demo.reps.exercise == "sentadilla" and not demo.hist
    out = demo.process(fr.copy(), 0.1)
    assert out.shape == fr.shape


def test_elige_el_mejor_modelo(tmp_path):
    from predict_realtime import mejor_modelo
    m = tmp_path / "models"
    m.mkdir()
    for nombre, f1 in (("plancha_mlp", 0.73), ("plancha_mlp_angulos", 0.89),
                       ("plancha_mlp_errores", 0.95), ("plancha_mlp_angulos_errores", 0.90)):
        (m / f"{nombre}.keras").write_text("x")
        (m / f"{nombre}.json").write_text(json.dumps({"f1_macro": f1}))
    assert mejor_modelo("plancha", carpeta=m).endswith("plancha_mlp_angulos.keras")
    assert mejor_modelo("plancha", errores=True, carpeta=m).endswith("plancha_mlp_errores.keras")
    assert mejor_modelo("sentadilla", carpeta=m).endswith("sentadilla_mlp.keras")      # no hay: el de siempre
