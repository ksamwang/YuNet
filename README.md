# OpenCV + YuNet 本地人脸检测

使用 OpenCV YuNet 在本地检测人脸。提供图片上传 HTTP 接口和 Docker 部署，也可以在本地通过命令行处理图片、视频和摄像头。

体验地址：[https://api.face.tapai.top:8443](https://api.face.tapai.top:8443)

## HTTP 接口

`POST /detect` 接收 `multipart/form-data` 图片文件，字段名为 `file`。返回示例（坐标仅为示意）：

```json
{
  "image_width": 1920,
  "image_height": 1080,
  "faces": [
    {"x": 320, "y": 180, "width": 200, "height": 250, "confidence": 0.98}
  ]
}
```

`x`、`y` 是人脸框左上角的像素坐标，`width`、`height` 是宽高；坐标基于 OpenCV 解码后的图像，范围限制在图像内，右下边界可用 `x + width`、`y + height` 计算。未检测到人脸时 `faces` 为空数组。默认置信度阈值为 0.8，可通过查询参数 `score` 调整；阈值降低可能增加误检。对于长边超过 480 像素的图片，程序会在原图和缩放图上分别检测并合并重叠结果，以改善大幅面人脸的识别；返回坐标仍以原图为准。应用不持久保存图片，上传时框架可能使用临时文件；接口最大上传 10 MiB，解码后最大 2000 万像素。无效图片返回 400，超过限制返回 413，未提供文件返回 422。`GET /health` 可检查服务状态。

例如，在运行服务的机器上：

```powershell
curl.exe -X POST -F "file=@D:\照片\合影.jpg" http://127.0.0.1:8000/detect
```

访问 `http://127.0.0.1:8000/` 可查看服务首页，通过首页进入交互式接口文档。也可直接访问 `http://127.0.0.1:8000/openapi`，在文档页面上传图片测试；`/docs` 保留为跳转入口，OpenAPI JSON 位于 `/openapi.json`。文档页面所需的 Swagger UI 资源随服务提供，使用时无需连接外部 CDN。详细说明参见 [接口文档](docs/API.md)。当前服务没有身份验证；如需对外提供服务，请在部署时配置访问控制和 HTTPS。

## Docker 部署

在已安装 Docker 和 Compose 的部署环境中，在仓库目录执行：

```sh
docker compose up -d --build
```

服务默认仅绑定部署机器的 `127.0.0.1:8000`。需要供其他机器访问时，按环境调整 `compose.yaml` 的端口映射并配置访问控制。停止服务使用 `docker compose down`。

完整步骤、访问方式、端口配置、更新和排障见 [Docker 部署文档](docs/DOCKER.md)。

## 本机开发

需要 Python 3.12：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-api.txt
.\.venv\Scripts\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8000
```

CLI 的画面中，矩形为人脸框，彩色点为五个人脸关键点，数字为检测置信度。以下命令在 PowerShell 中运行：

在 PowerShell 中进入本目录：

```powershell
cd E:\AIDEV\YuNet
```

## 摄像头

```powershell
.\.venv\Scripts\python.exe .\detect.py
```

默认使用编号 0 的摄像头，在窗口按 `Q` 或 `Esc` 退出。使用其他摄像头，例如编号 1：

```powershell
.\.venv\Scripts\python.exe .\detect.py --camera 1
```

也可以双击 `启动摄像头.bat`。

## 图片

```powershell
.\.venv\Scripts\python.exe .\detect.py --image "D:\照片\合影.jpg" --output ".\output\合影结果.png" --show
```

不指定 `--output` 时，结果存入 `output` 文件夹。图片默认只保存，加入 `--show` 可同时弹窗，按任意键关闭。

## 视频

```powershell
.\.venv\Scripts\python.exe .\detect.py --video "D:\视频\input.mp4" --output ".\output\result.mp4" --show
```

视频默认保存为 MP4；`--show` 可预览并按 `Q` 或 `Esc` 提前结束。输出视频不包含原视频音轨。如需检测较难识别的人脸，可尝试添加 `--score 0.7`；默认阈值为 0.8，阈值降低可能增加误检。

模型来自 [OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)，其许可证见 `models/LICENSE`。首页人像示例来自 [Pexels](https://www.pexels.com/photo/220453/)，使用条件参见 [Pexels 许可说明](https://www.pexels.com/license/)。可通过 `python detect.py --help` 查看 CLI 参数。
