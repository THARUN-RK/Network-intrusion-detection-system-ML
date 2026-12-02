"""
Tests for Live Model Error Counter, WebSocket updates, and strict labelled vs. unlabelled separation.
"""

import json
import pandas as pd
from fastapi.testclient import TestClient

import config
import preprocessing
from backend.app.main import app
from backend.app.live_eval_tracker import live_eval_tracker


def _sample_real_flows():
    raw_df = preprocessing.load_raw_dataset()
    X_raw, y_raw = preprocessing.preprocess_dataframe(raw_df)
    X_clean, y_clean, _ = preprocessing.clean_features_and_labels(X_raw, y_raw, True, True)
    _, X_test, _, y_test, _ = preprocessing.stratified_clean_split(
        X_clean, y_clean, test_size=config.TEST_SPLIT_RATIO, random_state=42
    )
    return X_test, y_test


def test_live_error_counter_labelled_vs_unlabelled_and_websocket():
    live_eval_tracker.reset()
    X_test, y_test = _sample_real_flows()

    # Load one known misclassified row from misclassified_flows.csv and one BENIGN row
    mis_df = pd.read_csv(config.BASE_DIR / "misclassified_flows.csv")
    mis_row_idx = int(mis_df.iloc[0]["original_row_index"])
    mis_actual = str(mis_df.iloc[0]["actual_label"])
    mis_features = X_test.loc[mis_row_idx].to_dict()

    benign_idx = y_test[y_test == "BENIGN"].index[0]
    benign_features = X_test.loc[benign_idx].to_dict()

    client = TestClient(app)

    # 1. Verify WebSocket pushes initial LIVE_EVAL_UPDATE on connect
    with client.websocket_connect("/ws/alerts") as ws:
        init_msg = json.loads(ws.receive_text())
        assert init_msg["type"] == "LIVE_EVAL_UPDATE"
        assert init_msg["data"]["live_total"] == 0

    # 2. Send a labelled correct flow (BENIGN)
    r1 = client.post("/api/metrics/live/evaluate", json={
        "features": benign_features,
        "actual_label": "BENIGN",
        "source_ip": "192.168.1.101",
        "destination_ip": "10.0.0.1",
    })
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["labelled"] is True
    assert d1["live_metrics"]["live_total"] == 1
    assert d1["live_metrics"]["live_correct"] == 1
    assert d1["live_metrics"]["live_errors"] == 0

    # 3. Send a labelled misclassified flow -> must increment live_errors and add to recent_errors
    r2 = client.post("/api/metrics/live/evaluate", json={
        "features": mis_features,
        "actual_label": mis_actual,
        "source_ip": "10.0.0.50",
        "destination_ip": "10.0.0.1",
    })
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["is_error"] is True
    assert d2["live_metrics"]["live_total"] == 2
    assert d2["live_metrics"]["live_correct"] == 1
    assert d2["live_metrics"]["live_errors"] == 1
    assert d2["live_metrics"]["live_accuracy_percent"] == 50.0
    assert d2["live_metrics"]["live_error_percent"] == 50.0
    assert len(d2["live_metrics"]["recent_errors"]) == 1
    assert d2["live_metrics"]["recent_errors"][0]["actual_label"] == mis_actual
    assert d2["live_metrics"]["recent_errors"][0]["predicted_label"] != mis_actual

    # 4. Send ordinary unlabelled flow -> must NEVER count as a verified model error!
    r3 = client.post("/api/metrics/live/evaluate", json={
        "features": mis_features,
        "source_ip": "203.0.113.5",
        "destination_ip": "10.0.0.1",
    })
    assert r3.status_code == 200
    d3 = r3.json()
    assert d3["labelled"] is False
    assert d3["is_error"] is False
    assert d3["live_metrics"]["live_total"] == 2
    assert d3["live_metrics"]["live_errors"] == 1
    assert d3["live_metrics"]["unlabelled_traffic"]["total"] == 1
    assert d3["live_metrics"]["unlabelled_traffic"]["attacks_detected"] == 1
