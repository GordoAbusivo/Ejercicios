"""Envoltorio de MediaPipe Pose (API nueva: PoseLandmarker).

La API vieja `mp.solutions.pose` fue eliminada de las versiones recientes de MediaPipe,
por eso se usa la API "Tasks". La interfaz pública es la misma de antes:

    ext = PoseExtractor()
    lm = ext.process(frame_bgr)   # (33, 4) coordenadas 3D en metros [x, y, z, visibilidad] o None
    ext.last_image                # (33, 4) del mismo cuadro, en píxeles de la imagen
    ext.draw(frame_bgr)           # dibuja el esqueleto del último cuadro
    ext.close()

`process` devuelve las coordenadas "world" de MediaPipe (metros, origen en la cadera,
y hacia abajo). Con ellas los ángulos casi no dependen de dónde está la cámara, así que
sirven aunque la cámara no quede exactamente de perfil (ver features.py).

Por defecto usa el modelo **heavy** de MediaPipe Pose (el más preciso; ver config.POSE_MODEL).

Diferencias a tener en cuenta:
  * La primera vez se descarga el modelo (.task) a models/. Si no hay internet, bájalo a mano
    (el mensaje de error trae el link) y déjalo en models/.
  * Hay que llamar `new_video()` al empezar cada video nuevo para reiniciar el seguimiento
    (extract_features.py ya lo hace). En la webcam no hace falta.
"""
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "{name}/float16/latest/{name}.task")
# model_complexity de la API vieja -> modelo equivalente
MODEL_NAMES = {0: "pose_landmarker_lite", 1: "pose_landmarker_full", 2: "pose_landmarker_heavy"}
MODEL_LEVEL = {"lite": 0, "full": 1, "heavy": 2}


def _level(model):
    """Acepta 'lite' / 'full' / 'heavy' o 0 / 1 / 2. None = el de config.POSE_MODEL."""
    if model is None:
        from config import POSE_MODEL
        model = POSE_MODEL
    return MODEL_LEVEL.get(model, model) if isinstance(model, str) else model

NUM_LANDMARKS = 33
FRAME_MS = 33  # paso de tiempo artificial entre cuadros (MediaPipe solo exige que crezca)

# Esqueleto que se dibuja (hombros, brazos, tronco, piernas y pies)
POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
    (27, 29), (29, 31), (28, 30), (30, 32),
]


def ensure_model(model=None):
    """Devuelve la ruta del modelo .task (por defecto config.POSE_MODEL = heavy), descargándolo
    a models/ si no existe."""
    name = MODEL_NAMES.get(_level(model))
    if name is None:
        raise ValueError(f"modelo de pose debe ser lite/full/heavy o 0/1/2 (recibí {model!r})")
    path = MODELS_DIR / f"{name}.task"
    if path.exists():
        return path

    url = MODEL_URL.format(name=name)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    print(f"Descargando modelo de MediaPipe ({name}) a {path} ...")
    try:
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)
    except Exception as e:  # noqa: BLE001
        tmp.unlink(missing_ok=True)
        raise SystemExit(
            f"No pude descargar el modelo de pose ({e}).\n"
            f"Bájalo a mano de:\n  {url}\n"
            f"y guárdalo como:\n  {path}"
        )
    return path


def _create_landmarker(model_path):
    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.PoseLandmarker.create_from_options(options)


def landmarks_to_array(landmarks, width, height):
    """Lista de 33 landmarks normalizados -> arreglo (33, 4) [x_px, y_px, z, visibilidad]."""
    out = np.zeros((len(landmarks), 4), dtype=float)
    for i, l in enumerate(landmarks):
        vis = getattr(l, "visibility", None)
        out[i] = (l.x * width, l.y * height, l.z, 0.0 if vis is None else vis)
    return out


def world_to_array(world, image=None):
    """Landmarks world (metros) -> arreglo (33, 4) [x, y, z, visibilidad].

    Si el landmark world no trae visibilidad, se toma la del landmark de imagen."""
    out = np.zeros((len(world), 4), dtype=float)
    for i, l in enumerate(world):
        vis = getattr(l, "visibility", None)
        if vis is None and image is not None:
            vis = getattr(image[i], "visibility", None)
        out[i] = (l.x, l.y, l.z, 0.0 if vis is None else vis)
    return out


class PoseExtractor:
    def __init__(self, model=None):
        self.model_path = ensure_model(model)
        self._landmarker = None
        self._ts = 0
        self.last_landmarks = None   # normalizados (0-1), del último cuadro con persona
        self.last_image = None       # (33, 4) en píxeles del último cuadro con persona
        self.new_video()

    def new_video(self):
        """Reinicia el seguimiento. Llamar al empezar cada video nuevo."""
        if self._landmarker is not None:
            self._landmarker.close()
        self._landmarker = _create_landmarker(self.model_path)
        self._ts = 0
        self.last_landmarks = None
        self.last_image = None

    def process(self, frame_bgr):
        """Devuelve landmarks 3D (33, 4) en metros [x, y, z, visibilidad] o None."""
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        self._ts += FRAME_MS
        res = self._landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), self._ts)
        if not res.pose_landmarks or not getattr(res, "pose_world_landmarks", None):
            self.last_landmarks = self.last_image = None
            return None
        self.last_landmarks = res.pose_landmarks[0]
        self.last_image = landmarks_to_array(self.last_landmarks, w, h)
        return world_to_array(res.pose_world_landmarks[0], self.last_landmarks)

    def draw(self, frame_bgr):
        """Dibuja el esqueleto del último cuadro procesado (si se detectó a alguien)."""
        if not self.last_landmarks:
            return
        h, w = frame_bgr.shape[:2]
        pts = [(int(l.x * w), int(l.y * h)) for l in self.last_landmarks]
        for a, b in POSE_CONNECTIONS:
            cv2.line(frame_bgr, pts[a], pts[b], (0, 200, 0), 2)
        for i in {i for pair in POSE_CONNECTIONS for i in pair}:
            cv2.circle(frame_bgr, pts[i], 4, (0, 0, 255), -1)

    def close(self):
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
