"""revisar_deteccion.py: tabla de cuadros válidos por video y hojas con el esqueleto."""
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
import revisar_deteccion as rd  # noqa: E402
import extract_features as ef  # noqa: E402
from test_extract_features import _video, fake_env  # noqa: E402,F401


def test_tabla_con_checkpoint(tmp_path):
    raw, ck = tmp_path / "raw", tmp_path / "ck"
    ck.mkdir()
    _video(raw / "plancha" / "correcta" / "ana_1.mp4", frames=60)       # 2 s a 30 fps -> 30 cuadros esperados
    _video(raw / "plancha" / "correcta" / "luis_1.mp4", frames=60)
    jobs, _ = ef.find_videos(raw)
    for job, n in zip(jobs, (28, 6)):
        with open(ef._ckpt_file(ck, job), "wb") as fh:
            pickle.dump((f"x: {n} cuadros → 0 ventanas", [], []), fh)
    t = rd.tabla(jobs, ck).set_index("video")
    assert t.loc["ana_1.mp4", "estado"] == "BIEN" and t.loc["luis_1.mp4", "estado"] == "REVISAR"
    assert t.loc["luis_1.mp4", "porcentaje"] == 20


def test_hojas(tmp_path, fake_env):
    import cv2
    import pose_utils
    raw = tmp_path / "raw"
    _video(raw / "plancha" / "correcta" / "ana_1.mp4", frames=40)
    _video(raw / "plancha" / "correcta" / "luis_1.mp4", frames=40)
    jobs, _ = ef.find_videos(raw)
    img = rd.hoja_de_carpeta([j[3] for j in jobs], "plancha", pose_utils.PoseExtractor(), 3, alto=60)
    assert img.shape[0] == 2 * 64 and img.shape[1] > 170
    cv2.imwrite(str(tmp_path / "h.jpg"), img)
