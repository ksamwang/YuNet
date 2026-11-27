"""HTTP interface for image face detection with OpenCV YuNet."""
from contextlib import asynccontextmanager
from math import ceil, floor
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

MODEL = Path(__file__).resolve().parent / "models" / "face_detection_yunet_2023mar.onnx"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 20_000_000
detector = None
detector_lock = Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global detector
    detector = cv2.FaceDetectorYN.create(str(MODEL), "", (320, 320), 0.9, 0.3, 5000)
    yield
    detector = None


app = FastAPI(title="YuNet Face Detection", version="1.0.0", lifespan=lifespan)


class Face(BaseModel):
    x: int
    y: int
    width: int
    height: int
    confidence: float


class DetectionResult(BaseModel):
    image_width: int
    image_height: int
    faces: list[Face]


@app.get("/health")
def health():
    return {"status": "ok"}


def detect_image(content: bytes) -> DetectionResult:
    try:
        image = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        image = None
    if image is None:
        raise HTTPException(status_code=400, detail="Unable to decode image")
    height, width = image.shape[:2]
    if height * width > MAX_PIXELS:
        raise HTTPException(status_code=413, detail="Image exceeds 20 megapixels")
    # FaceDetectorYN's input size is mutable; serialize each size/detect pair.
    with detector_lock:
        detector.setInputSize((width, height))
        _, found = detector.detect(image)
    faces = []
    if found is not None:
        for face in found:
            x, y, w, h = (float(v) for v in face[:4])
            x0 = max(0, min(width, floor(x)))
            y0 = max(0, min(height, floor(y)))
            x1 = max(0, min(width, ceil(x + w)))
            y1 = max(0, min(height, ceil(y + h)))
            if x1 > x0 and y1 > y0:
                faces.append(Face(x=x0, y=y0, width=x1-x0, height=y1-y0,
                                  confidence=round(float(face[14]), 4)))
    return DetectionResult(image_width=width, image_height=height, faces=faces)


@app.post("/detect", response_model=DetectionResult)
async def detect(file: UploadFile = File(...)):
    try:
        content = await file.read(MAX_UPLOAD_BYTES + 1)
    finally:
        await file.close()
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image upload exceeds 10 MiB")
    return await run_in_threadpool(detect_image, content)
