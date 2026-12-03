"""
Tests for Phase 4 Engineering Quality:
- /health exposes model_version
- Optional X-API-Key guard when NIDS_API_KEY is configured
- Sliding-window rate limiter returns 429 when limit exceeded
"""

from fastapi.testclient import TestClient

from backend.app.main import app
import backend.app.security as security


def test_health_exposes_model_version():
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    d = resp.json()
    assert d["status"] == "healthy"
    assert d["model_version"] == "svm-rbf-cicids2017-v2.1"


def test_optional_api_key_and_rate_limit(monkeypatch):
    client = TestClient(app)
    monkeypatch.setenv("NIDS_API_KEY", "test-secret-key")
    r_unauth = client.post("/api/intel/fused", json={"ip_address": "8.8.8.8"})
    assert r_unauth.status_code == 401

    monkeypatch.delenv("NIDS_API_KEY", raising=False)
    monkeypatch.setattr(security, "RATE_LIMIT_RPM", 2)
    security._REQUEST_LOG.clear()
    r1 = client.post("/api/intel/fused", json={"ip_address": "invalid"})
    r2 = client.post("/api/intel/fused", json={"ip_address": "invalid"})
    r3 = client.post("/api/intel/fused", json={"ip_address": "invalid"})
    assert r1.status_code == 422
    assert r2.status_code == 422
    assert r3.status_code == 429
    monkeypatch.setattr(security, "RATE_LIMIT_RPM", 120)
    security._REQUEST_LOG.clear()
