"""
Tests for Misclassified Data Investigation & Feature-Level Error Analysis.
"""

import json
import pandas as pd
from fastapi.testclient import TestClient

import config
from backend.app.main import app


def test_misclassified_flows_csv_exact_48_and_71_features():
    csv_path = config.BASE_DIR / "misclassified_flows.csv"
    assert csv_path.exists(), "misclassified_flows.csv must exist"

    df = pd.read_csv(csv_path)
    assert len(df) == 48, f"Expected exactly 48 misclassified records, got {len(df)}"

    required_meta = [
        "original_row_index",
        "flow_id",
        "source_ip",
        "destination_ip",
        "source_port",
        "destination_port",
        "protocol",
        "actual_label",
        "predicted_label",
        "prediction_confidence",
        "actual_label_confidence",
    ]
    for col in required_meta:
        assert col in df.columns, f"Missing column {col}"

    # Verify every row is genuinely misclassified
    assert (df["actual_label"] != df["predicted_label"]).all()

    # Verify all 71 statistical features are present (11 metadata cols + 71 features = 82 cols)
    assert len(df.columns) == 82


def test_error_analysis_api_and_filters():
    client = TestClient(app)
    resp = client.get("/api/error-analysis")
    assert resp.status_code == 200
    data = resp.json()

    assert data["verified"] is True
    assert data["total_test_records"] == 3000
    assert data["misclassified_records_count"] == 48
    assert len(data["records"]) == 48
    assert data["data_integrity_audit"]["missing_rows_during_loading_or_preprocessing"] == 0
    assert data["data_integrity_audit"]["missing_rows_during_prediction"] == 0
    assert data["data_integrity_audit"]["missing_feature_values_in_test"] == 0
    assert len(data["top_differing_features"]) > 0
    assert len(data["possible_reasons"]) > 0

    for cat in ["BENIGN", "Bot", "SSH-Patator", "Web Attack"]:
        f_resp = client.get(f"/api/error-analysis?category={cat}")
        assert f_resp.status_code == 200
        f_data = f_resp.json()
        assert f_data["filtered_records_count"] > 0
        for rec in f_data["records"]:
            assert rec["actual_label"] == cat or rec["predicted_label"] == cat


def test_error_analysis_csv_download():
    client = TestClient(app)
    resp = client.get("/api/error-analysis/download")
    assert resp.status_code == 200
    assert "text/csv" in resp.headers.get("content-type", "")
    lines = [ln for ln in resp.text.strip().splitlines() if ln.strip()]
    assert len(lines) == 49  # 1 header + 48 records
