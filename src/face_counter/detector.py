from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp

_MODEL_DIR = Path(__file__).resolve().parents[2] / "models"
_MODELS = {
    0: (
        "https://storage.googleapis.com/mediapipe-models/face_detector/"
        "blaze_face_short_range/float16/latest/blaze_face_short_range.tflite",
        _MODEL_DIR / "blaze_face_short_range.tflite",
    ),
    1: (
        "https://storage.googleapis.com/mediapipe-models/face_detector/"
        "blaze_face_full_range/float16/latest/blaze_face_full_range.tflite",
        _MODEL_DIR / "blaze_face_full_range.tflite",
    ),
}


@dataclass(frozen=True)
class FaceBox:
    x: int
    y: int
    width: int
    height: int
    confidence: float


def _ensure_model(model_selection: int) -> Path:
    url, path = _MODELS[model_selection]
    if path.exists():
        return path
    _MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading face model to {path} ...")
    urllib.request.urlretrieve(url, path)
    return path


class FaceDetector:
    def __init__(
        self,
        min_detection_confidence: float = 0.5,
        model_selection: int = 0,
    ) -> None:
        model_path = _ensure_model(model_selection)
        options = mp.tasks.vision.FaceDetectorOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            min_detection_confidence=min_detection_confidence,
        )
        self._detector = mp.tasks.vision.FaceDetector.create_from_options(options)

    def detect(self, frame_bgr, timestamp_ms: int) -> list[FaceBox]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._detector.detect_for_video(mp_image, timestamp_ms)
        if not result.detections:
            return []

        boxes: list[FaceBox] = []
        for det in result.detections:
            bb = det.bounding_box
            score = det.categories[0].score if det.categories else 0.0
            boxes.append(
                FaceBox(
                    x=bb.origin_x,
                    y=bb.origin_y,
                    width=bb.width,
                    height=bb.height,
                    confidence=float(score),
                )
            )
        return boxes

    def close(self) -> None:
        self._detector.close()

    def __enter__(self) -> FaceDetector:
        return self

    def __exit__(self, *_) -> None:
        self.close()
