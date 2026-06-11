from __future__ import annotations

import cv2

from face_counter.detector import FaceBox


def draw_faces(frame, faces: list[FaceBox]) -> None:
    for i, face in enumerate(faces, start=1):
        x2 = face.x + face.width
        y2 = face.y + face.height
        cv2.rectangle(frame, (face.x, face.y), (x2, y2), (0, 220, 80), 2)
        label = f"#{i} {face.confidence:.2f}"
        cv2.putText(
            frame,
            label,
            (face.x, max(face.y - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 220, 80),
            2,
            cv2.LINE_AA,
        )


def draw_hud(frame, count: int, fps: float) -> None:
    cv2.rectangle(frame, (8, 8), (280, 72), (20, 20, 20), -1)
    cv2.putText(
        frame,
        f"Faces: {count}",
        (16, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (16, 62),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (180, 180, 180),
        1,
        cv2.LINE_AA,
    )
