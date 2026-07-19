"""
API 路由定义

端点:
  GET   /                    → 渲染前端页面
  GET   /api/models          → 获取可用模型列表
  POST  /api/predict         → 单张图片预测
  POST  /api/predict/batch   → 批量图片预测
"""
import os
import uuid
import logging
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, File, UploadFile, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates

from app.config import (
    UPLOAD_FOLDER, ALLOWED_EXTENSIONS, MAX_IMAGE_DIMENSION,
    DEFAULT_TOP_K, DEFAULT_MAX_WORKERS,
)
from models.loader import (
    get_model_factory, get_available_models, get_labels, reload_model_factory,
)

logger = logging.getLogger(__name__)

router = APIRouter()
templates = Jinja2Templates(directory="templates")

# 确保上传目录存在
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# ====================== 辅助函数 ======================

def _check_extension(filename: str) -> bool:
    """检查文件扩展名是否允许"""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _check_image_dimension(file_bytes: bytes) -> bool:
    """
    快速检查图片尺寸是否超限（仅读取头部信息，不加载全图）
    使用 PIL 的 `Image.open` + 仅访问 size 属性
    """
    from PIL import Image
    import io
    try:
        img = Image.open(io.BytesIO(file_bytes))
        w, h = img.size
        return w <= MAX_IMAGE_DIMENSION and h <= MAX_IMAGE_DIMENSION
    except Exception:
        return False


def _save_upload(file: UploadFile, suffix: str, file_bytes: bytes) -> str:
    """保存上传文件到 uploads 目录，返回绝对路径"""
    unique_name = f"{uuid.uuid4().hex}_{file.filename}"
    save_path = os.path.join(UPLOAD_FOLDER, unique_name)
    with open(save_path, "wb") as f:
        f.write(file_bytes)
    return save_path


# ====================== 页面路由 ======================

@router.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """渲染主页"""
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "models": get_available_models(),
            "default_top_k": DEFAULT_TOP_K,
        },
    )


# ====================== API 路由 ======================

@router.get("/api/models")
async def list_models():
    """获取支持的模型列表"""
    return {
        "models": get_available_models(),
        "current": get_model_factory().model_name,
    }


@router.post("/api/predict")
async def predict_single(
    file: UploadFile = File(...),
    model: str = Form("alexnet"),
    top_k: int = Form(DEFAULT_TOP_K),
    local_weights: Optional[str] = Form(None),
):
    """
    单张图片预测

    参数:
      - file: 上传的图片文件
      - model: 模型名称 (alexnet / vgg16)
      - top_k: 返回 Top-K 结果 (1~20)
      - local_weights: 本地权重路径（可选）
    """
    # --- 校验 ---
    if not file.filename:
        raise HTTPException(400, "未选择文件")

    if not _check_extension(file.filename):
        raise HTTPException(400, f"不支持的文件类型，允许: {', '.join(ALLOWED_EXTENSIONS)}")

    contents = await file.read()
    if len(contents) == 0:
        raise HTTPException(400, "文件内容为空")

    if not _check_image_dimension(contents):
        raise HTTPException(400, f"图片尺寸超过限制 ({MAX_IMAGE_DIMENSION}x{MAX_IMAGE_DIMENSION})")

    if top_k < 1 or top_k > 20:
        top_k = DEFAULT_TOP_K

    if model not in get_available_models():
        raise HTTPException(400, f"不支持的模型: {model}")

    # --- 模型切换（如果需要）---
    factory = get_model_factory()
    if factory.model_name != model:
        factory.switch_model(model, local_weights)

    # --- 保存 & 预测 ---
    suffix = file.filename.rsplit(".", 1)[1].lower()
    file_path = _save_upload(file, suffix, contents)

    try:
        predictions = factory.predict(file_path, top_k)
        return {
            "success": True,
            "image_url": f"/static/uploads/{os.path.basename(file_path)}",
            "model_used": factory.model_name,
            "predictions": [
                {"class": p[0], "confidence": f"{p[1]:.2f}%"} for p in predictions
            ],
        }
    except Exception as e:
        logger.exception("预测异常")
        raise HTTPException(500, f"预测失败: {str(e)}")


@router.post("/api/predict/batch")
async def predict_batch(
    files: list[UploadFile] = File(...),
    model: str = Form("alexnet"),
    top_k: int = Form(DEFAULT_TOP_K),
):
    """
    批量图片预测（最多同时处理 10 张）

    参数:
      - files: 多个图片文件
      - model: 模型名称
      - top_k: Top-K
    """
    if len(files) > 10:
        raise HTTPException(400, "批量上传最多支持 10 张图片")

    if model not in get_available_models():
        raise HTTPException(400, f"不支持的模型: {model}")

    factory = get_model_factory()
    if factory.model_name != model:
        factory.switch_model(model)

    paths: list[str] = []
    for f in files:
        if not f.filename or not _check_extension(f.filename):
            continue
        suffix = f.filename.rsplit(".", 1)[1].lower()
        f_bytes = f.file.read()
        if len(f_bytes) == 0:
            continue
        path = _save_upload(f, suffix, f_bytes)
        paths.append(path)

    if not paths:
        raise HTTPException(400, "没有有效的图片文件")

    batch_results = factory.predict_batch(paths, top_k)

    return {
        "success": True,
        "total": len(batch_results),
        "model_used": factory.model_name,
        "results": [
            {
                "filename": r["filename"],
                "image_url": f"/static/uploads/{r['filename']}",
                "predictions": [
                    {"class": p[0], "confidence": f"{p[1]:.2f}%"}
                    for p in r["predictions"]
                ],
            }
            for r in batch_results
        ],
    }


@router.post("/api/reload")
async def reload_model(
    model: str = Form("alexnet"),
    max_workers: int = Form(DEFAULT_MAX_WORKERS),
    local_weights: Optional[str] = Form(None),
):
    """重新加载模型（切换模型或更新权重）"""
    try:
        reload_model_factory(
            model_name=model,
            max_workers=max_workers,
            local_weights_path=local_weights,
        )
        return {"success": True, "model": model, "max_workers": max_workers}
    except Exception as e:
        raise HTTPException(500, f"模型加载失败: {str(e)}")
