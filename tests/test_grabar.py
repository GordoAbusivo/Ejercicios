"""grabar.py con una "cámara" que es un video y MediaPipe simulado."""
import sys
from pathlib import Path

import pytest

pytest.importorskip("mediapipe")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import grabar  # noqa: E402
import pose_utils  # noqa: E402
from test_extract_features import FakeLandmarker, _video  # noqa: E402


def test_muestras_por_cuadros():
    # 20 s a 15 fps = 300 cuadros → ventanas de 30 que avanzan de 15 en 15
    assert grabar.muestras_por_cuadros(300) == 19
    assert grabar.muestras_por_cuadros(30) == 1 and grabar.muestras_por_cuadros(20) == 1
    assert grabar.muestras_por_cuadros(5) == 0


def test_graba_tomas_numeradas_y_cuenta(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(pose_utils, "ensure_model", lambda c=None: Path("falso.task"))
    monkeypatch.setattr(pose_utils, "_create_landmarker", lambda p: FakeLandmarker())
    monkeypatch.setattr(grabar, "PoseExtractor", pose_utils.PoseExtractor)
    cam = tmp_path / "camara.mp4"
    _video(cam, frames=600)
    raw = tmp_path / "raw"
    (raw / "plancha" / "correcta").mkdir(parents=True)
    _video(raw / "plancha" / "correcta" / "miguel_007.mp4", frames=300)   # ya había una toma

    monkeypatch.setattr(sys, "argv", ["x", "--exercise", "plancha", "--clase", "correcta", "--persona", "Miguel",
                                      "--camara", str(cam), "--raw", str(raw), "--no-window", "--tomas", "2",
                                      "--cuenta", "0", "--segundos", "0.3"])
    grabar.main()
    hechos = sorted(p.name for p in (raw / "plancha" / "correcta").glob("*.mp4"))
    assert hechos == ["miguel_007.mp4", "miguel_008.mp4", "miguel_009.mp4"]     # sigue la numeración
    out = capsys.readouterr().out
    assert "plancha:" in out and "faltan" in out
    c = grabar.conteo(raw, "plancha")["plancha"]
    assert c["correcta"] == (3, 9)   # la de 10 s da 9 muestras; las de 0.3 s no alcanzan para una


def test_clase_invalida(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["x", "--exercise", "plancha", "--clase", "incorrecta_no_baja",
                                      "--persona", "ana"])
    with pytest.raises(SystemExit):
        grabar.main()
