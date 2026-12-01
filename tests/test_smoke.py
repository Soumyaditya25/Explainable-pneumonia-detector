"""Smoke tests: verify the environment can import and run everything we need.

These are NOT the PRD tests (TEST-01..08 come in later phases).
They only prove the venv, torch, and FastAPI stack work on this machine.
"""
import importlib


def test_core_imports():
    for module in [
        "torch",
        "torchvision",
        "torchxrayvision",
        "pytorch_grad_cam",
        "fastapi",
        "PIL",
        "numpy",
        "sklearn",
        "matplotlib",
        "httpx",
    ]:
        importlib.import_module(module)


def test_torch_tensor_cpu():
    import torch

    x = torch.randn(4, 4)
    assert (x @ x).shape == (4, 4)
    assert not x.requires_grad


def test_fastapi_testclient_boots():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    app = FastAPI()

    @app.get("/health")
    def health():
        return {"status": "ok"}

    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}
