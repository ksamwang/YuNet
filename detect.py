#!/usr/bin/env python3
"""Detect faces with OpenCV's YuNet model in an image, video or webcam."""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "face_detection_yunet_2023mar.onnx"


def arguments():
    parser = argparse.ArgumentParser(description="OpenCV + YuNet face detection")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--image", type=Path, help="input image")
    source.add_argument("--video", type=Path, help="input video")
    source.add_argument("--camera", type=int, default=None, help="camera index (default: 0)")
    parser.add_argument("--output", type=Path, help="output image or video path")
    parser.add_argument("--score", type=float, default=0.9, help="confidence threshold (default: 0.9)")
    parser.add_argument("--show", action="store_true", help="show the image or video while processing")
    args = parser.parse_args()
    if not 0 <= args.score <= 1:
        parser.error("--score must be between 0 and 1")
    if args.output and not (args.image or args.video):
        parser.error("--output requires --image or --video")
    return args


def annotate(detector, frame):
    height, width = frame.shape[:2]
    detector.setInputSize((width, height))
    _, faces = detector.detect(frame)
    if faces is None:
        return 0
    colors = [(255, 0, 0), (0, 0, 255), (0, 255, 0), (255, 0, 255), (0, 255, 255)]
    for face in faces:
        x, y, w, h = (int(round(v)) for v in face[:4])
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, f"{face[14]:.2f}", (x, max(15, y - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
        for i, color in enumerate(colors):
            px, py = (int(round(v)) for v in face[4 + i * 2:6 + i * 2])
            cv2.circle(frame, (px, py), 2, color, 2)
    return len(faces)


def read_image(path):
    # imdecode/fromfile also handles Windows paths containing Chinese characters.
    if not path.is_file():
        raise ValueError(f"Image does not exist: {path}")
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not decode image: {path}")
    return image


def save_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix not in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
        raise ValueError("Image output must use .jpg, .jpeg, .png, .bmp or .webp")
    success, encoded = cv2.imencode(suffix, image)
    if not success:
        raise ValueError(f"Could not encode image: {path}")
    encoded.tofile(str(path))


def run(args):
    if not MODEL.is_file():
        raise ValueError(f"Model not found: {MODEL}")
    detector = cv2.FaceDetectorYN.create(str(MODEL), "", (320, 320), args.score, 0.3, 5000)
    if args.image:
        image = read_image(args.image)
        count = annotate(detector, image)
        output = args.output or ROOT / "output" / f"detected_{args.image.stem}.png"
        if output.resolve() == args.image.resolve():
            raise ValueError("Output must be different from the input image")
        save_image(output, image)
        print(f"Faces detected: {count}\nSaved: {output.resolve()}")
        if args.show:
            cv2.imshow("YuNet face detection - press any key", image)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return

    is_video = args.video is not None
    if is_video and not args.video.is_file():
        raise ValueError(f"Video does not exist: {args.video}")
    output = args.output or ROOT / "output" / f"detected_{args.video.stem}.mp4" if is_video else None
    if is_video and output.resolve() == args.video.resolve():
        raise ValueError("Output must be different from the input video")
    if output and output.suffix.lower() != ".mp4":
        raise ValueError("Video output must use .mp4")
    capture = cv2.VideoCapture(str(args.video) if is_video else (args.camera if args.camera is not None else 0))
    if not capture.isOpened():
        capture.release()
        raise ValueError("Could not open video or camera. Check the path or camera index.")
    writer = None
    frames = 0
    max_faces = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            count = annotate(detector, frame)
            frames += 1
            max_faces = max(max_faces, count)
            if is_video:
                if writer is None:
                    output.parent.mkdir(parents=True, exist_ok=True)
                    fps = capture.get(cv2.CAP_PROP_FPS)
                    if not np.isfinite(fps) or fps <= 0:
                        fps = 25.0
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                    if not writer.isOpened():
                        raise ValueError(f"Could not create video: {output}")
                writer.write(frame)
            if not is_video or args.show:
                cv2.imshow("YuNet face detection - Q to quit", frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
    if frames == 0:
        raise ValueError("No frames could be read from the video or camera")
    print(f"Frames processed: {frames}; maximum faces in a frame: {max_faces}")
    if is_video:
        print(f"Saved: {output.resolve()}")


if __name__ == "__main__":
    try:
        run(arguments())
    except (ValueError, OSError, cv2.error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
