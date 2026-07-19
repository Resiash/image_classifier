# Deep Image Classifier

基于 **FastAPI + PyTorch + AlexNet/VGG16** 的深度学习图像分类全栈应用。

---

## 功能特性

- 手写 **AlexNet** 和 **VGG16** 完整网络结构
- 加载 ImageNet 官方预训练权重（或本地自定义权重）
- **单张 / 批量** 图片上传识别
- **拖拽上传** + 文件选择器双入口
- **模型运行时热切换**（AlexNet ↔ VGG16）
- **Top-K 可配置**（3 / 5 / 10）
- **并发控制** — 线程池限流 + GPU 单卡锁
- **自动 API 文档** — Swagger UI (`/docs`) + ReDoc (`/redoc`)
- **识别历史** — 浏览器 localStorage 持久化
- **优雅降级** — 模型加载失败 / 图片损坏时返回模拟结果

## 项目结构

```
image-classifier/
├── app/
│   ├── __init__.py         # 应用包
│   ├── main.py             # FastAPI 入口 + uvicorn 启动
│   ├── routes.py           # API 路由（预测/批量/模型管理）
│   └── config.py           # 集中配置
├── models/
│   ├── __init__.py
│   ├── alexnet.py          # 手写 AlexNet 网络
│   ├── vggnet.py           # 手写 VGG16 网络
│   └── loader.py           # 模型工厂 + 并发控制
├── templates/
│   └── index.html          # 前端页面（拖拽/批量/配置 UI）
├── static/
│   └── uploads/            # 上传图片存储
├── tests/
│   └── test_api.py         # pytest 测试（6 个 TestClass, 22 项）
├── weights/                # 本地权重存放目录
├── requirements.txt
└── imagenet_class_index.json
```

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 启动服务
python -m app.main

# 3. 打开浏览器访问
#    前端页面: http://localhost:8000
#    API 文档: http://localhost:8000/docs
#    ReDoc:   http://localhost:8000/redoc
```

## API 端点

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/` | 前端页面 |
| GET | `/api/models` | 获取模型列表 |
| POST | `/api/predict` | 单张图片预测 |
| POST | `/api/predict/batch` | 批量图片预测（最多 10 张） |
| POST | `/api/reload` | 重新加载/切换模型 |
| GET | `/docs` | Swagger 交互式 API 文档 |
| GET | `/redoc` | ReDoc 风格 API 文档 |

## 运行测试

```bash
python -m pytest tests/test_api.py -v
```

## 对比原版示例的改进

| 改进项 | 原版 (Flask) | 新版 (FastAPI) |
|--------|-------------|----------------|
| 框架 | Flask (同步) | FastAPI (异步) |
| 模型 | 仅 AlexNet | AlexNet + VGG16 可切换 |
| 上传 | 单张 | 单张 + 批量（最多 10 张） |
| 前端 | 基础 Bootstrap | 深色主题 + 拖拽 + 历史 |
| 并发 | 无控制 | ThreadPool + Semaphore + Lock |
| 文档 | 无 | 自动 Swagger + ReDoc |
| 配置 | 散落代码中 | 集中 `config.py` |
| 安全 | 基础 | MIME + 尺寸校验 + 超时控制 |
