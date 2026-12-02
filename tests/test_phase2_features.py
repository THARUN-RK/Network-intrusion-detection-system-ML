"""
Tests for Phase 2 ML Improvements:
- Model Comparison, Imbalance Study, CV, Calibration, Normalized CM, Data Quality in /api/metrics
- Lazy-loaded /api/explain Top-5 feature attributions
- Compact Isolation Forest & SHAP background artifacts (< 500 KB)
"""

from fastapi.testclient import TestClient

import config
from backend.app.main import app


def test_phase2_artifacts_are_compact():
    iso_path = config.MODELS_DIR / "isolation_forest.pkl"
    bg_path = config.MODELS_DIR / "shap_background.joblib"
    assert iso_path.exists()
    assert bg_path.exists()
    assert iso_path.stat().st_size < 512 * 1024
    assert bg_path.stat().st_size < 512 * 1024


def test_api_metrics_contains_phase2_sections():
    client = TestClient(app)
    resp = client.get("/api/metrics")
    assert resp.status_code == 200
    d = resp.json()

    assert len(d["model_comparison"]) >= 3
    assert len(d["imbalance_comparison"]) >= 2
    assert "accuracy_mean" in d["cv_summary"]
    assert "brier_score_baseline_attack" in d["calibration"]
    assert len(d["confusion_matrix_normalized"]) == len(d["classes"])
    assert "cleaning_applied" in d["data_quality"]
    assert all("roc_auc" in r and "pr_auc" in r for r in d["per_class"])


def test_api_explain_returns_top_5_features():
    client = TestClient(app)
    resp = client.post("/api/explain", json={
        "features": {
            "Destination Port": 80,
            "Flow Duration": 1200000,
            "Total Fwd Packets": 12,
            "Total Backward Packets": 8,
            "Flow Bytes/s": 45000.0,
        }
    })
    assert resp.status_code == 200
    data = resp.json()
    assert "predicted_class" in data
    assert len(data["top_features"]) == 5
    for item in data["top_features"]:
        assert "feature" in item
        assert "contribution" in item
        assert item["direction"] in ("pushes_toward", "pushes_away")
