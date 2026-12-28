"""MediaPipe hand tracking: 21 points per hand."""
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

MODEL = Path(__file__).resolve().parents[1] / "models" / "hand_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"


def model():
    """The hand model's path. Downloaded on first use."""
    if not MODEL.exists():
        MODEL.parent.mkdir(parents=True, exist_ok=True)
        part = MODEL.with_suffix(".part")
        print("Downloading the hand model (about 8 MB, first run only)…")
        try:
            urllib.request.urlretrieve(MODEL_URL, part)
        except OSError as problem:
            part.unlink(missing_ok=True)
            raise SystemExit(f"Couldn't download the hand model ({problem}). Check your connection and try again.")
        part.rename(MODEL)
    return MODEL


@dataclass(frozen=True)
class Hand:
    side: str
    score: float
    px: np.ndarray      # (21, 2) pixel coords
    z: np.ndarray       # (21,) relative depth
    world: np.ndarray   # (21, 3) metres, origin near hand centre


class HandTracker:
    def __init__(self) -> None:
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model())),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.4,
            min_hand_presence_confidence=0.4,
            min_tracking_confidence=0.4,
        )
        self._lm = vision.HandLandmarker.create_from_options(options)
        self._ts = -1

    def detect(self, rgb: np.ndarray, ts_ms: int) -> list:
        self._ts = max(ts_ms, self._ts + 1)
        res = self._lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), self._ts)
        h, w = rgb.shape[:2]
        hands = []
        for i, lms in enumerate(res.hand_landmarks):
            cat = res.handedness[i][0] if i < len(res.handedness) and res.handedness[i] else None
            world = res.hand_world_landmarks[i] if i < len(res.hand_world_landmarks) else lms
            hands.append(Hand(
                side=cat.category_name if cat else "Hand",
                score=cat.score if cat else 0.0,
                px=np.array([(p.x * w, p.y * h) for p in lms], np.float32),
                z=np.array([p.z for p in lms], np.float32),
                world=np.array([(p.x, p.y, p.z) for p in world], np.float32),
            ))
        return hands

    def close(self) -> None:
        self._lm.close()
