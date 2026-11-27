# Docker 部署指南

本文以 Linux 服务器上的 Docker Compose 为例。服务使用 **CPU** 推理，不需要 NVIDIA GPU；首页、接口文档、检测模型和页面资源都包含在镜像中。

仓库中的部署配置是从源码**本地构建镜像**，不需要预先从镜像仓库拉取 YuNet 成品镜像。首次构建需要联网拉取 Python 基础镜像并安装 Python 依赖；模型文件已包含在仓库中，不需要在容器启动时额外下载。

> 本文依据仓库配置编写；开发机未安装 Docker，镜像构建和运行尚未在 Docker 环境验证。首次部署时请按下方步骤检查构建日志和实际接口响应。

## 1. 准备环境

部署机器需要：

- 已安装并启动 Docker Engine，以及 Docker Compose 插件（使用 `docker compose` 命令）。
- 已安装 Git 和 `curl`。
- 能访问 GitHub、基础镜像仓库和 Python 包索引；如果部署环境无法联网，需要按其网络环境提前准备镜像、依赖及源码。
- 主机上的 `8000` 端口可用，或者按本文后面的步骤改成其他端口。
- 当前用户有权限使用 Docker。如果提示权限不足，请按所用系统的 Docker 安装说明配置，或在命令前使用适当的提权方式。

Docker 安装方式取决于操作系统，可参考 [Docker Engine 官方安装说明](https://docs.docker.com/engine/install/) 和 [Docker Compose 安装说明](https://docs.docker.com/compose/install/)。在部署机器上检查：

```bash
docker --version
docker compose version
docker info
git --version
curl --version
```

`docker info` 能正常显示服务器信息，才说明当前用户可以连接到 Docker 服务。本文使用的是 `docker compose`，不是旧版独立命令 `docker-compose`。

## 2. 下载项目

在部署服务器上选择一个存放项目的目录，例如：

```bash
git clone https://github.com/ksamwang/YuNet.git
cd YuNet
```

后续 Compose 命令均在该项目目录执行。确认目录中存在部署文件和模型：

```bash
ls Dockerfile compose.yaml models/face_detection_yunet_2023mar.onnx
```

仓库不包含用户测试图片。项目首页自带一张用于演示的照片，下面会用它测试接口。

## 3. 构建并启动

```bash
docker compose up -d --build
```

该命令构建镜像，并在后台启动名为 `yunet` 的 Compose 服务。首次运行需要下载依赖，耗时取决于网络和机器性能。

查看运行状态和日志：

```bash
docker compose ps
docker compose logs --tail=100 yunet
```

启动成功时，日志中应能看到类似 `Application startup complete` 和 Uvicorn 监听 `0.0.0.0:8000` 的信息。容器内部监听所有网卡，但默认的宿主机端口映射只允许从**部署机器本机**访问，具体见第 5 节。

项目没有配置 Docker `HEALTHCHECK`；请使用下面的 HTTP 请求确认服务可用，而不是仅凭容器处于运行状态判断。

## 4. 验证服务和接口

以下命令在**部署服务器本机**执行：

```bash
curl -fsS http://127.0.0.1:8000/health
```

预期返回：

```json
{"status":"ok"}
```

服务地址：

| 路径 | 用途 |
| --- | --- |
| `http://127.0.0.1:8000/` | 服务首页 |
| `http://127.0.0.1:8000/openapi` | 交互式接口文档，可以上传图片测试 |
| `http://127.0.0.1:8000/openapi.json` | OpenAPI JSON 描述 |
| `http://127.0.0.1:8000/health` | 服务状态接口 |
| `http://127.0.0.1:8000/detect` | 人脸检测接口，使用 POST 请求 |

用项目自带的示例照片测试检测接口：

```bash
curl -fsS -X POST \
  -F 'file=@static/assets/demo-portrait.jpg' \
  http://127.0.0.1:8000/detect
```

预期返回包含 `image_width`、`image_height` 和 `faces` 数组的 JSON；其中每个人脸有 `x`、`y`、`width`、`height` 和 `confidence`。不同运行环境下，数值可能有细微差异。`faces: []` 表示接口正常处理了图片，但没有检测到达到阈值的人脸。

换成自己的图片时，将路径改为服务器上实际存在的文件：

```bash
curl -fsS -X POST \
  -F 'file=@/path/to/photo.jpg' \
  'http://127.0.0.1:8000/detect?score=0.8'
```

`score` 是可选的置信度阈值，范围 0 到 1，默认值为 `0.8`；降低阈值可能增加误检。接口限制单个上传文件不超过 **10 MiB**，解码后图片不超过 **2000 万像素**。字段和错误码详见[接口文档](API.md)。

## 5. 从其他机器访问

默认 `compose.yaml` 中的端口映射是：

```yaml
ports:
  - "127.0.0.1:8000:8000"
```

格式为 `宿主机地址:宿主机端口:容器端口`。这个配置将服务限制在**部署服务器自己的** `127.0.0.1:8000` 上：你在自己电脑的浏览器中输入 `127.0.0.1`，访问的是自己电脑，不是远程服务器。

### 方式一：通过 SSH 隧道访问

无需更改默认配置。在自己的电脑上执行（替换用户名和服务器地址）：

```bash
ssh -L 8000:127.0.0.1:8000 user@server-address
```

保持 SSH 连接，然后在**自己的电脑**上访问 `http://127.0.0.1:8000/`。如果自己电脑的 8000 端口已占用，可改为 `ssh -L 18000:127.0.0.1:8000 user@server-address`，并在浏览器访问 `http://127.0.0.1:18000/`。

### 方式二：开放宿主机端口

如需局域网或其他服务器直接访问，可另建一个完整的 Compose 文件 `compose.deploy.yaml`：

```yaml
services:
  yunet:
    build: .
    ports:
      - "0.0.0.0:8000:8000"
    restart: unless-stopped
```

如果已经用默认配置启动，先停止原容器，然后使用新文件启动：

```bash
docker compose down
docker compose -f compose.deploy.yaml up -d --build
docker compose -f compose.deploy.yaml ps
```

其他机器可通过 `http://服务器IP:8000/` 访问。需要同时检查服务器防火墙、云服务商安全组和网络路由是否允许访问。若只希望绑定特定网卡，将 `0.0.0.0` 改为该网卡的实际 IP。

**当前应用没有身份验证，也没有内置 HTTPS。**开放端口会让能连接该端口的客户端访问服务。对外提供时应结合部署环境配置访问控制和 HTTPS，例如通过反向代理处理；反向代理的请求体大小限制也应允许超过 10 MiB 的表单请求体，以免在请求到达应用前被拦截。应用自身的 10 MiB 文件限制仍然生效。

使用自定义文件后，状态、日志、更新和停止等命令都要带上相同的 `-f compose.deploy.yaml`，例如：

```bash
docker compose -f compose.deploy.yaml logs --tail=100 yunet
docker compose -f compose.deploy.yaml down
```

### 修改宿主机端口

如果宿主机的 8000 端口已被占用，可以在自定义 Compose 文件中改为：

```yaml
ports:
  - "127.0.0.1:18000:8000"
```

容器内仍监听 8000；重建启动后通过 `http://127.0.0.1:18000/` 访问。Compose 文件中的端口变更需要重新执行对应的 `docker compose ... up -d` 才会应用。

## 6. 日常维护

以下命令使用默认 `compose.yaml`；如果使用了自定义 Compose 文件，请在 `compose` 后加上对应的 `-f` 参数。

```bash
# 查看状态
docker compose ps

# 实时查看日志，按 Ctrl+C 退出日志查看
docker compose logs -f --tail=100 yunet

# 重启服务
docker compose restart yunet

# 停止并移除容器及 Compose 网络
docker compose down
```

更新到仓库最新版本：

```bash
git pull
docker compose up -d --build
docker compose ps
curl -fsS http://127.0.0.1:8000/health
```

更新源码后需要重新构建镜像；仅执行 `docker compose restart` 不会把新代码放进现有镜像。如果本地修改了 Git 跟踪的文件，先检查 `git status` 并妥善处理修改，再更新。

配置中的 `restart: unless-stopped` 会在容器异常退出或 Docker 服务重新启动时按该策略尝试恢复；手动停止的容器不会因此立即自行启动。

当前配置没有挂载持久化数据卷。应用不持久保存上传图片，但 Web 框架处理上传时可能使用临时文件；停止容器前请确认没有在容器内手动存放需要保留的数据。

## 7. 常见问题

**`docker compose` 不存在或 `docker info` 连接失败**

检查 Docker Engine 是否启动、Compose 插件是否安装、当前用户是否有 Docker 访问权限，然后重新运行第 1 节的检查命令。

**构建时无法拉取镜像或安装依赖**

查看 `docker compose logs` 或构建命令中的错误，检查服务器是否能访问基础镜像仓库和 Python 包索引，以及所使用的网络代理或镜像源配置。模型已在仓库中，无需另行下载。

**提示端口已被占用**

检查宿主机 8000 端口是否被其他程序或已有容器使用；使用第 5 节的自定义端口示例，或停用冲突的服务。

**服务器本机可以访问，其他机器无法访问**

默认端口只绑定 `127.0.0.1`，请使用 SSH 隧道或按第 5 节调整端口映射。然后检查服务器防火墙、安全组以及客户端访问的 IP 和端口。

**启动后没有返回正常结果**

先运行 `docker compose ps` 和 `docker compose logs --tail=100 yunet`，再请求 `/health`。确认项目中的模型文件存在且构建时被复制进镜像；如果是部署在非 x86 的架构上，也需核查该架构是否有匹配的基础镜像和 Python 依赖。

**上传返回 413、400 或 422**

413 表示文件或解码后的图片超过限制；400 表示图片无法解码；422 通常表示未按 `multipart/form-data` 提交必填的 `file` 字段。如果使用反向代理，也要检查代理本身的请求体限制。
