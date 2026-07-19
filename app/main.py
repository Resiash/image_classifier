"""
FastAPI 应用入口 — 图像分类服务

运行方式:
  uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

或:
  python -m app.main
"""
import os
import sys

# 确保项目根目录在路径中
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.config import HOST, PORT
from app.routes import router

# ====================== FastAPI 应用实例 ======================
app = FastAPI(
    title="Deep Image Classifier",
    description="基于 AlexNet / VGG16 的深度学习图像分类服务\n"
                "支持单张 / 批量上传、模型切换、并发推理控制",
    version="2.0.0",
    docs_url="/docs",       # Swagger UI
    redoc_url="/redoc",     # ReDoc 文档
)

# ====================== 挂载静态文件 ======================
app.mount("/static", StaticFiles(directory="static"), name="static")

# ====================== 注册路由 ======================
app.include_router(router)


# ====================== 直接运行入口 ======================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host=HOST, port=PORT, reload=True)
