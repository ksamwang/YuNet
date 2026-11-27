# YuNet 人脸检测接口文档

服务启动后，访问 `http://127.0.0.1:8000/openapi` 查看交互式文档，可以通过 **Try it out** 上传图片并发送请求。`/docs` 会跳转到同一页面，`/openapi.json` 提供机器可读的 OpenAPI 描述。文档所需的 Swagger UI 文件由服务提供，无需访问外部 CDN。

地址中的 `127.0.0.1:8000` 是默认配置；从其他机器访问时应使用部署环境实际配置的地址。

## 检测人脸

`POST /detect`

请求使用 `multipart/form-data`，包含一个必填的 `file` 字段，其内容为需要检测的图片。单个文件最多 **10 MiB**，图片解码后最多 **2000 万像素**。接口支持多人脸检测，可选查询参数 `score` 为置信度阈值，范围 0 到 1，默认为 **0.8**。阈值降低可能增加误检；如需沿用原先阈值可设置 `score=0.9`。

Linux / macOS 示例：

```bash
curl -X POST -F 'file=@/path/to/photo.jpg' http://127.0.0.1:8000/detect
curl -X POST -F 'file=@/path/to/photo.jpg' 'http://127.0.0.1:8000/detect?score=0.9'
```

Windows PowerShell 示例：

```powershell
curl.exe -X POST -F "file=@D:\照片\合影.jpg" http://127.0.0.1:8000/detect
```

成功返回 HTTP 200，例如：

```json
{
  "image_width": 512,
  "image_height": 512,
  "faces": [
    {"x": 207, "y": 182, "width": 147, "height": 208, "confidence": 0.909}
  ]
}
```

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `image_width` | 整数 | OpenCV 解码后的图片宽度，单位为像素 |
| `image_height` | 整数 | OpenCV 解码后的图片高度，单位为像素 |
| `faces` | 数组 | 检测到的人脸；无结果时为 `[]` |
| `faces[].x` / `faces[].y` | 整数 | 人脸框左上角坐标，单位为像素 |
| `faces[].width` / `faces[].height` | 整数 | 人脸框宽度和高度，单位为像素 |
| `faces[].confidence` | 数字 | 检测置信度，范围为 0 到 1 |

坐标以解码后图片的左上角为原点，横坐标向右、纵坐标向下递增。矩形框经过边界裁剪；右下边界为 `x + width`、`y + height`，可按 `image[y:y+height, x:x+width]` 裁剪。长边超过 480 像素时还会对缩放图进行一次检测，并与原图检测结果去重；返回的坐标始终对应原图。

常见错误：

| 状态码 | 示例响应 | 含义 |
| --- | --- | --- |
| 400 | `{"detail":"Unable to decode image"}` | 图片无法解码 |
| 413 | `{"detail":"Image upload exceeds 10 MiB"}` | 文件超过大小限制 |
| 413 | `{"detail":"Image exceeds 20 megapixels"}` | 解码后超过像素限制 |
| 422 | `{"detail":[...]}` | 缺少 `file` 字段或请求格式无效，具体内容由接口返回 |

## 服务状态

`GET /health` 成功时返回 HTTP 200：

```json
{"status": "ok"}
```

## 数据和访问

应用不持久保存上传图片；上传时 Web 框架可能使用临时文件。接口当前没有身份验证。需要跨机器访问或向外开放时，应在部署环境配置访问控制和 HTTPS。
