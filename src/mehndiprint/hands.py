"""MediaPipe hand landmarks, scaled back to full-resolution pixel coordinates."""

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from mehndiprint.paths import HAND_LANDMARKER_PATH, HAND_LANDMARKER_URL

WRIST = 0
# finger -> (tip, distal joint, proximal joint) landmark indices.
# For the thumb the "distal joint" is the IP joint.
FINGER_LANDMARKS = {
    "thumb": (4, 3, 2),
    "index": (8, 7, 6),
    "middle": (12, 11, 10),
    "ring": (16, 15, 14),
    "little": (20, 19, 18),
}


@dataclass
class Hand:
    landmarks: np.ndarray  # (21, 2) float, full-resolution pixels (x, y)
    score: float
    label: str = ""        # MediaPipe handedness ("Left"/"Right"), which assumes a MIRRORED selfie image

    def side_rear_camera(self) -> str:
        """Anatomical hand for an un-mirrored rear-camera photo: MediaPipe's label flipped."""
        return {"Left": "R", "Right": "L"}.get(self.label, "")

    def tip_dip(self, finger: str) -> tuple[np.ndarray, np.ndarray]:
        tip, dip, _ = FINGER_LANDMARKS[finger]
        return self.landmarks[tip], self.landmarks[dip]

    def bbox_area(self) -> float:
        span = self.landmarks.max(0) - self.landmarks.min(0)
        return float(span[0] * span[1])


def ensure_model(path: Path = HAND_LANDMARKER_PATH) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(HAND_LANDMARKER_URL, path)
    return path


class HandDetector:
    def __init__(self, model_path: Path | None = None, num_hands: int = 2, min_confidence: float = 0.3):
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python import vision

        opts = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path or ensure_model())),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=num_hands,
            min_hand_detection_confidence=min_confidence,
            min_hand_presence_confidence=min_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(opts)

    def detect(self, img_bgr: np.ndarray, max_side: int = 1600) -> list[Hand]:
        import mediapipe as mp

        h, w = img_bgr.shape[:2]
        scale = min(1.0, max_side / max(h, w))
        small = cv2.resize(img_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        rgb = np.ascontiguousarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        res = self._landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        hands = []
        for i, lms in enumerate(res.hand_landmarks):
            pts = np.array([[p.x * w, p.y * h] for p in lms], dtype=np.float64)
            cat = res.handedness[i][0] if res.handedness else None
            hands.append(Hand(pts, float(cat.score) if cat else 1.0, cat.category_name if cat else ""))
        return hands

    def largest(self, img_bgr: np.ndarray) -> Hand | None:
        hands = self.detect(img_bgr)
        return max(hands, key=Hand.bbox_area) if hands else None
