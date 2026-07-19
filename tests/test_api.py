"""
FastAPI 应用测试 — pytest

运行:
  cd image-classifier
  pip install pytest httpx
  pytest tests/test_api.py -v
"""
import os
import sys
import io
import json
import tempfile
from pathlib import Path

import pytest
from PIL import Image

# 确保项目根目录在路径中
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.main import app
from models.loader import get_labels, get_available_models, ModelFactory


# ===================== 测试客户端 =====================

@pytest.fixture
def client():
    """FastAPI TestClient"""
    from httpx import ASGITransport, AsyncClient
    transport = ASGITransport(app=app)
    return AsyncClient(transport=transport, base_url="http://test")


# ===================== 辅助函数 =====================

def _create_test_image(size=(224, 224), color="red", fmt="png") -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", size, color=color)
    img.save(buf, format=fmt)
    return buf.getvalue()


# ===================== 1. 数据加载测试 =====================

class TestDataLoading:
    def test_labels_loaded(self):
        labels = get_labels()
        assert len(labels) > 0
        # 1000 类或 15 类备用
        assert len(labels) in (1000, 15)
        assert all(isinstance(v, str) for v in labels.values())

    def test_available_models(self):
        models = get_available_models()
        assert "alexnet" in models
        assert "vgg16" in models


# ===================== 2. 模型推理测试 =====================

class TestModelInference:
    def test_model_factory_creation(self):
        factory = ModelFactory(device="cpu", max_workers=2)
        assert factory.model is not None
        assert factory.model_name == "alexnet"

    def test_model_switch(self):
        factory = ModelFactory(device="cpu", max_workers=2)
        factory.switch_model("vgg16")
        assert factory.model_name == "vgg16"

    def test_predict_output_format(self):
        factory = ModelFactory(device="cpu", max_workers=2)

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            Image.new("RGB", (224, 224), color="blue").save(tmp.name)
            tmp_path = tmp.name

        try:
            results = factory.predict(tmp_path, top_k=3)
            assert isinstance(results, list)
            assert len(results) == 3
            for name, conf in results:
                assert isinstance(name, str)
                assert isinstance(conf, float)
                assert 0 <= conf <= 100
        finally:
            os.unlink(tmp_path)

    def test_predict_fallback(self):
        """无效图片应返回优雅降级结果"""
        factory = ModelFactory(device="cpu", max_workers=2)

        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tmp:
            tmp.write(b"not an image")
            tmp_path = tmp.name

        try:
            results = factory.predict(tmp_path)
            assert len(results) == 5
        finally:
            os.unlink(tmp_path)

    def test_predict_batch(self):
        factory = ModelFactory(device="cpu", max_workers=2)
        paths = []
        for color in ["red", "green", "blue"]:
            tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
            Image.new("RGB", (224, 224), color=color).save(tmp.name)
            tmp.close()
            paths.append(tmp.name)

        try:
            results = factory.predict_batch(paths, top_k=3)
            assert len(results) == 3
            for r in results:
                assert "filename" in r
                assert "predictions" in r
                assert len(r["predictions"]) == 3
        finally:
            import time
            time.sleep(0.3)  # 等待线程完全释放文件句柄
            for p in paths:
                try:
                    os.unlink(p)
                except PermissionError:
                    pass  # Windows 偶尔延迟释放，忽略

    def test_inference_lock(self):
        """验证 GPU 锁存在"""
        factory = ModelFactory(device="cpu", max_workers=2)
        assert hasattr(factory, "_inference_lock")
        assert hasattr(factory, "_semaphore")


# ===================== 3. API 接口测试 =====================

@pytest.mark.asyncio
class TestAPI:
    async def test_index(self, client):
        resp = await client.get("/")
        assert resp.status_code == 200
        assert b"Deep Image Classifier" in resp.content

    async def test_list_models(self, client):
        resp = await client.get("/api/models")
        assert resp.status_code == 200
        data = resp.json()
        assert "models" in data
        assert "current" in data

    async def test_predict_no_file(self, client):
        resp = await client.post("/api/predict")
        assert resp.status_code == 422  # FastAPI 自动校验

    async def test_predict_empty_filename(self, client):
        resp = await client.post(
            "/api/predict",
            files={"file": ("", b"", "image/png")},
            data={"model": "alexnet", "top_k": 5},
        )
        # FastAPI Pydantic 校验拒绝空文件名，返回 422（等同于我们的 400 校验）
        assert resp.status_code in (400, 422)

    async def test_predict_invalid_extension(self, client):
        resp = await client.post(
            "/api/predict",
            files={"file": ("test.txt", b"fake", "text/plain")},
            data={"model": "alexnet", "top_k": 5},
        )
        assert resp.status_code == 400

    async def test_predict_valid_image(self, client):
        img_bytes = _create_test_image()
        resp = await client.post(
            "/api/predict",
            files={"file": ("test.png", img_bytes, "image/png")},
            data={"model": "alexnet", "top_k": 5},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["success"] is True
        assert "image_url" in data
        assert "predictions" in data
        assert len(data["predictions"]) == 5
        for p in data["predictions"]:
            assert "class" in p
            assert "confidence" in p
            assert "%" in p["confidence"]

    async def test_predict_with_vgg16(self, client):
        img_bytes = _create_test_image()
        resp = await client.post(
            "/api/predict",
            files={"file": ("test.png", img_bytes, "image/png")},
            data={"model": "vgg16", "top_k": 3},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["model_used"] == "vgg16"
        assert len(data["predictions"]) == 3

    async def test_predict_invalid_model(self, client):
        img_bytes = _create_test_image()
        resp = await client.post(
            "/api/predict",
            files={"file": ("test.png", img_bytes, "image/png")},
            data={"model": "resnet50", "top_k": 5},
        )
        assert resp.status_code == 400


# ===================== 4. 批量 API 测试 =====================

@pytest.mark.asyncio
class TestBatchAPI:
    async def test_batch_predict(self, client):
        files = [
            ("files", ("a.png", _create_test_image(color="red"), "image/png")),
            ("files", ("b.png", _create_test_image(color="green"), "image/png")),
        ]
        resp = await client.post(
            "/api/predict/batch",
            files=files,
            data={"model": "alexnet", "top_k": 3},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["success"] is True
        assert data["total"] == 2
        assert "results" in data
        assert len(data["results"]) == 2

    async def test_batch_too_many(self, client):
        files = [
            ("files", (f"{i}.png", _create_test_image(), "image/png"))
            for i in range(11)
        ]
        resp = await client.post(
            "/api/predict/batch",
            files=files,
            data={"model": "alexnet", "top_k": 3},
        )
        assert resp.status_code == 400

    async def test_batch_no_valid_files(self, client):
        resp = await client.post(
            "/api/predict/batch",
            files=[("files", ("a.txt", b"fake", "text/plain"))],
            data={"model": "alexnet", "top_k": 3},
        )
        assert resp.status_code == 400


# ===================== 5. 模型重载 API 测试 =====================

@pytest.mark.asyncio
class TestReloadAPI:
    async def test_reload_model(self, client):
        resp = await client.post(
            "/api/reload",
            data={"model": "alexnet", "max_workers": 2},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["success"] is True
        assert data["model"] == "alexnet"

    async def test_reload_invalid_model(self, client):
        resp = await client.post(
            "/api/reload",
            data={"model": "invalid_model", "max_workers": 2},
        )
        assert resp.status_code == 500


# ===================== 6. 集成测试 =====================

@pytest.mark.asyncio
class TestIntegration:
    async def test_full_workflow(self, client):
        """端到端测试: 首页 → 模型列表 → 单张预测 → 批量预测"""
        # Step 1: 首页
        r1 = await client.get("/")
        assert r1.status_code == 200

        # Step 2: 模型列表
        r2 = await client.get("/api/models")
        assert r2.status_code == 200
        models = r2.json()["models"]
        assert "alexnet" in models

        # Step 3: 单张预测
        img = _create_test_image()
        r3 = await client.post(
            "/api/predict",
            files={"file": ("test.png", img, "image/png")},
            data={"model": "alexnet", "top_k": 5},
        )
        assert r3.status_code == 200

        # Step 4: 批量预测
        files = [
            ("files", ("a.png", _create_test_image(color="blue"), "image/png")),
            ("files", ("b.png", _create_test_image(color="yellow"), "image/png")),
        ]
        r4 = await client.post(
            "/api/predict/batch",
            files=files,
            data={"model": "alexnet", "top_k": 3},
        )
        assert r4.status_code == 200
        assert r4.json()["total"] == 2
