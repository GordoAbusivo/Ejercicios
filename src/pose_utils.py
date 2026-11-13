"""Envoltorio de MediaPipe Pose."""
import cv2
import numpy as np
import mediapipe as mp

_mp_pose = mp.solutions.pose
_mp_draw = mp.solutions.drawing_utils


class PoseExtractor:
    def __init__(self, model_complexity=1):
        self.pose = _mp_pose.Pose(
            static_image_mode=False,
            model_complexity=model_complexity,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.last_results = None

    def process(self, frame_bgr):
        """Devuelve landmarks (33, 4) en píxeles [x, y, z, visibilidad] o None."""
        h, w = frame_bgr.shape[:2]
        res = self.pose.process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        self.last_results = res
        if not res.pose_landmarks:
            return None
        return np.array(
            [[l.x * w, l.y * h, l.z, l.visibility] for l in res.pose_landmarks.landmark],
            dtype=float,
        )

    def draw(self, frame_bgr):
        if self.last_results and self.last_results.pose_landmarks:
            _mp_draw.draw_landmarks(
                frame_bgr, self.last_results.pose_landmarks, _mp_pose.POSE_CONNECTIONS
            )

    def close(self):
        self.pose.close()
