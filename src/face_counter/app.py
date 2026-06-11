from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

from face_counter.detector import DetectorMode, FaceDetector
from face_counter.draw import draw_faces, draw_hud


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Face detection and counter (webcam or image)."
    )
    parser.add_argument(
        "--image",
        type=Path,
        help="Detect faces on a still image instead of webcam",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Where to save annotated image (default: <image>_detected.jpg)",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera device index (default: 0)",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1280,
        help="Capture width",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=720,
        help="Capture height",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.1,
        help="Min detection confidence 0..1",
    )
    parser.add_argument(
        "--model",
        type=int,
        choices=(0, 1),
        default=1,
        help="0=short range (~2m), 1=full range (~5m, better for groups)",
    )
    parser.add_argument(
        "--nms",
        type=float,
        default=0.05,
        help="Min NMS threshold inside MediaPipe (lower keeps more nearby faces)",
    )
    parser.add_argument(
        "--multi-scale",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="For images: run detector at several scales (default: on)",
    )
    return parser.parse_args(argv)


def run_image(args: argparse.Namespace) -> int:
    frame = cv2.imread(str(args.image))
    if frame is None:
        print(f"Cannot read image: {args.image}", file=sys.stderr)
        return 1

    with FaceDetector(
        min_detection_confidence=args.confidence,
        model_selection=args.model,
        mode=DetectorMode.IMAGE,
        min_suppression_threshold=args.nms,
    ) as detector:
        faces = detector.detect_image(frame, multi_scale=args.multi_scale)

    draw_faces(frame, faces)
    draw_hud(frame, len(faces), fps=0.0)

    output = args.output
    if output is None:
        output = args.image.with_name(f"{args.image.stem}_detected.jpg")

    cv2.imwrite(str(output), frame)
    print(f"Detected {len(faces)} face(s). Saved to {output}")
    return 0


def run_webcam(args: argparse.Namespace) -> int:
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(f"Cannot open camera {args.camera}", file=sys.stderr)
        return 1

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    window = "Face Counter"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    fps = 0.0
    t_prev = time.perf_counter()
    t_start = time.perf_counter()

    try:
        with FaceDetector(
            min_detection_confidence=args.confidence,
            model_selection=args.model,
            mode=DetectorMode.VIDEO,
            min_suppression_threshold=args.nms,
        ) as detector:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Failed to read frame", file=sys.stderr)
                    break

                timestamp_ms = int((time.perf_counter() - t_start) * 1000)
                faces = detector.detect(frame, timestamp_ms)
                draw_faces(frame, faces)
                draw_hud(frame, len(faces), fps)
                cv2.imshow(window, frame)

                t_now = time.perf_counter()
                dt = t_now - t_prev
                if dt > 0:
                    fps = 0.9 * fps + 0.1 * (1.0 / dt)
                t_prev = t_now

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return 0


def run(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.image is not None:
        return run_image(args)
    return run_webcam(args)


if __name__ == "__main__":
    raise SystemExit(run())
