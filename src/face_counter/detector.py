from __future__ import annotations

import enum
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
_IMAGE_SCALES = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)


class DetectorMode(enum.Enum):
    IMAGE = "image"
    VIDEO = "video"


@dataclass(frozen=True)
class FaceBox:
    x: int
    y: int
    width: int
    height: int
    confidence: float


def _iou(a: FaceBox, b: FaceBox) -> float:
    ax2, ay2 = a.x + a.width, a.y + a.height
    bx2, by2 = b.x + b.width, b.y + b.height
    ix1, iy1 = max(a.x, b.x), max(a.y, b.y)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = a.width * a.height + b.width * b.height - inter
    return inter / union


def _merge_boxes(boxes: list[FaceBox], iou_threshold: float = 0.35) -> list[FaceBox]:
    ranked = sorted(boxes, key=lambda box: box.confidence, reverse=True)
    kept: list[FaceBox] = []
    for box in ranked:
        if all(_iou(box, other) < iou_threshold for other in kept):
            kept.append(box)
    return kept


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
        min_detection_confidence: float = 0.1,
        model_selection: int = 1,
        mode: DetectorMode = DetectorMode.VIDEO,
        min_suppression_threshold: float = 0.3,
    ) -> None:
        model_path = _ensure_model(model_selection)
        running_mode = (
            mp.tasks.vision.RunningMode.IMAGE
            if mode is DetectorMode.IMAGE
            else mp.tasks.vision.RunningMode.VIDEO
        )
        options = mp.tasks.vision.FaceDetectorOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=running_mode,
            min_detection_confidence=min_detection_confidence,
            min_suppression_threshold=min_suppression_threshold,
        )
        self._mode = mode
        self._detector = mp.tasks.vision.FaceDetector.create_from_options(options)

    def detect(self, frame_bgr, timestamp_ms: int = 0) -> list[FaceBox]:
        if self._mode is DetectorMode.IMAGE:
            return self._detect_frame(frame_bgr, scale=1.0)
        return self._detect_video_frame(frame_bgr, timestamp_ms)

    def detect_image(
        self,
        frame_bgr,
        *,
        multi_scale: bool = True,
    ) -> list[FaceBox]:
        if not multi_scale:
            return self._detect_frame(frame_bgr, scale=1.0)

        boxes: list[FaceBox] = []
        for scale in _IMAGE_SCALES:
            boxes.extend(self._detect_frame(frame_bgr, scale=scale))
        return _merge_boxes(boxes)

    def _detect_frame(self, frame_bgr, scale: float) -> list[FaceBox]:
        if scale != 1.0:
            h, w = frame_bgr.shape[:2]
            frame_bgr = cv2.resize(
                frame_bgr,
                (int(w * scale), int(h * scale)),
                interpolation=cv2.INTER_LINEAR,
            )

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._detector.detect(mp_image)
        return self._parse_result(result, inv_scale=1.0 / scale)

    def _detect_video_frame(self, frame_bgr, timestamp_ms: int) -> list[FaceBox]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._detector.detect_for_video(mp_image, timestamp_ms)
        return self._parse_result(result, inv_scale=1.0)

    def _parse_result(self, result, inv_scale: float) -> list[FaceBox]:
        if not result.detections:
            return []

        boxes: list[FaceBox] = []
        for det in result.detections:
            bb = det.bounding_box
            score = det.categories[0].score if det.categories else 0.0
            boxes.append(
                FaceBox(
                    x=int(bb.origin_x * inv_scale),
                    y=int(bb.origin_y * inv_scale),
                    width=int(bb.width * inv_scale),
                    height=int(bb.height * inv_scale),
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
