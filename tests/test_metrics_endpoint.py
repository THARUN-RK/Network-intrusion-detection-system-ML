"""
Tests for GET /api/metrics endpoint and metrics.json integrity.
"""

from pathlib import Path
from fastapi.testclient import TestClient

from backend.app.main import app
from verify_metrics import verify_metrics


def test_api_metrics_returns_real_metrics():
    verify_metrics()
    client = TestClient(app)
    resp = client.get("/api/metrics")
    assert resp.status_code == 200
    data = resp.json()

    for key in [
        "generated_at",
        "dataset",
        "n_features",
        "n_train",
        "n_test",
        "classes",
        "hyperparameters",
        "accuracy",
        "error_rate",
        "macro",
        "weighted",
        "per_class",
        "confusion_matrix",
        "latency_ms",
        "class_metadata",
    ]:
        assert key in data

    assert abs(data["error_rate"] - (1.0 - data["accuracy"])) < 1e-6
    assert len(data["per_class"]) == len(data["classes"])


def test_api_metrics_returns_404_when_missing(tmp_path, monkeypatch):
    # Point api_live.__file__ lookup away by temporarily moving metrics.json check via Path.exists
    import backend.app.routes.api_live as api_live

    orig_exists = Path.exists

    def fake_exists(self):
        if self.name == "metrics.json":
            return False
        return orig_exists(self)

    monkeypatch.setattr(Path, "exists", fake_exists)
    client = TestClient(app)
    resp = client.get("/api/metrics")
    assert resp.status_code == 404
    assert "metrics.json not found" in resp.json()["detail"]
