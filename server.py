"""HTTP interface for image face detection with OpenCV YuNet."""
from contextlib import asynccontextmanager
from math import ceil, floor
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from face_detection import detect_faces

MODEL = Path(__file__).resolve().parent / "models" / "face_detection_yunet_2023mar.onnx"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 20_000_000
detector = None
detector_lock = Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global detector
    detector = cv2.FaceDetectorYN.create(str(MODEL), "", (320, 320), 0.8, 0.3, 5000)
    yield
    detector = None


app = FastAPI(
    title="YuNet 人脸检测 API",
    version="1.0.0",
    description=(
        "上传图片，返回 YuNet 检测到的人脸框及置信度。"
        "坐标以 OpenCV 解码后的图像左上角为原点，单位为像素。"
        "默认置信度阈值为 0.8，可通过 score 参数调整；使用原图和缩放图检测。"
        "应用不持久保存图片，上传时框架可能使用临时文件。"
    ),
    docs_url=None,
    lifespan=lifespan,
)
app.mount("/static/swagger-ui", StaticFiles(directory=Path(__file__).resolve().parent / "static" / "swagger-ui"), name="swagger-ui")
app.mount("/assets", StaticFiles(directory=Path(__file__).resolve().parent / "static" / "assets"), name="assets")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(Path(__file__).resolve().parent / "static" / "index.html")


@app.get("/openapi", include_in_schema=False)
def api_docs(request: Request):
    root = request.scope.get("root_path", "").rstrip("/")
    return get_swagger_ui_html(
        openapi_url=f"{root}{app.openapi_url}",
        title="YuNet 人脸检测 API 文档",
        swagger_js_url=f"{root}/static/swagger-ui/swagger-ui-bundle.js",
        swagger_css_url=f"{root}/static/swagger-ui/swagger-ui.css",
        swagger_favicon_url=f"{root}/static/swagger-ui/favicon-32x32.png",
    )


@app.get("/docs", include_in_schema=False)
def docs_alias(request: Request):
    return RedirectResponse(url=f"{request.scope.get('root_path', '').rstrip('/')}/openapi")


class Face(BaseModel):
    x: int = Field(description="人脸框左上角横坐标，单位：像素", examples=[207])
    y: int = Field(description="人脸框左上角纵坐标，单位：像素", examples=[182])
    width: int = Field(description="人脸框宽度，单位：像素", examples=[147])
    height: int = Field(description="人脸框高度，单位：像素", examples=[208])
    confidence: float = Field(description="检测置信度，范围为 0 到 1", examples=[0.909])


class DetectionResult(BaseModel):
    image_width: int = Field(description="解码后的图片宽度，单位：像素", examples=[512])
    image_height: int = Field(description="解码后的图片高度，单位：像素", examples=[512])
    faces: list[Face] = Field(description="检测到的人脸；没有人脸时为空数组")


@app.get("/health", summary="检查服务状态", description="服务已启动时返回状态 `ok`。")
def health():
    return {"status": "ok"}


def detect_image(content: bytes, score: float) -> DetectionResult:
    try:
        image = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        image = None
    if image is None:
        raise HTTPException(status_code=400, detail="Unable to decode image")
    height, width = image.shape[:2]
    if height * width > MAX_PIXELS:
        raise HTTPException(status_code=413, detail="Image exceeds 20 megapixels")
    # FaceDetectorYN's input size is mutable; serialize the full multi-scale pass.
    with detector_lock:
        detector.setScoreThreshold(score)
        found = detect_faces(detector, image)
    faces = []
    if found:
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


@app.post(
    "/detect",
    response_model=DetectionResult,
    summary="检测图片中的人脸",
    description=(
        "以 `multipart/form-data` 格式上传一张图片，字段名为 `file`。"
        "上传文件不超过 10 MiB，解码后不超过 2000 万像素。"
        "通过查询参数 `score` 设置置信度阈值，默认 0.8，较低阈值可能增加误检。"
        "返回的矩形框已经限制在图片范围内，右下角为 `(x + width, y + height)`。"
        "如果图片没有人脸，`faces` 返回空数组。"
    ),
    responses={
        200: {"description": "检测成功", "content": {"application/json": {"example": {
            "image_width": 512, "image_height": 512,
            "faces": [{"x": 207, "y": 182, "width": 147, "height": 208, "confidence": 0.909}],
        }}}},
        400: {"description": "图片无法解码", "content": {"application/json": {"example": {"detail": "Unable to decode image"}}}},
        413: {"description": "文件超过 10 MiB 或解码后的图片超过 2000 万像素", "content": {"application/json": {"examples": {
            "upload": {"summary": "文件过大", "value": {"detail": "Image upload exceeds 10 MiB"}},
            "pixels": {"summary": "图片像素过多", "value": {"detail": "Image exceeds 20 megapixels"}},
        }}}},
        422: {"description": "缺少 file 字段或请求格式无效"},
    },
)
async def detect(
    file: UploadFile = File(..., description="需要检测的图片文件，最大 10 MiB"),
    score: float = Query(0.8, ge=0, le=1, description="检测置信度阈值；降低可能增加误检"),
):
    try:
        content = await file.read(MAX_UPLOAD_BYTES + 1)
    finally:
        await file.close()
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image upload exceeds 10 MiB")
    return await run_in_threadpool(detect_image, content, score)
