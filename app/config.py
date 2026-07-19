"""
应用配置 — 集中管理所有可调参数
"""
import os

# 项目根目录
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 上传文件保存路径（绝对路径）
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")

# 上传限制
MAX_CONTENT_LENGTH = 32 * 1024 * 1024  # 32 MB
MAX_IMAGE_DIMENSION = 4096              # 最大图片边长

# 允许的图片扩展名
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "gif", "webp", "bmp"}

# 默认 Top-K
DEFAULT_TOP_K = 5

# 支持的模型
AVAILABLE_MODELS = ["alexnet", "vgg16"]

# 并发控制
DEFAULT_MAX_WORKERS = 4

# 服务监听配置
HOST = "0.0.0.0"
PORT = 8000
