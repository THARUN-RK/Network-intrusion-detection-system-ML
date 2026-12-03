"""
Tests for Phase 3 Features:
- POST /api/intel/fused (Engine A + Engine B fused score, MITRE, firewall rules)
- POST /api/analyze/upload & GET /api/analyze/upload/download/{job_id}
- Analyst workflow: alert filters, analyst_note, FALSE_POSITIVE feedback export
- One-click PDF incident report (/api/reports/incident/{ip})
"""

from unittest.mock import AsyncMock, patch
from fastapi.testclient import TestClient

import config
import database
from backend.app.main import app


def test_fused_risk_endpoint_mocked_intel():
    mock_intel = {
        "ip_address": "185.220.101.5",
        "abuseipdb": {"available": True, "status": "SUCCESS", "abuse_confidence_score": 85, "total_reports": 40},
        "virustotal": {"available": True, "status": "SUCCESS", "malicious_count": 6, "total_engines": 90},
    }
    client = TestClient(app)
    with patch("backend.app.services.fused_risk.analyze_ip_threat", new=AsyncMock(return_value=mock_intel)):
        resp = client.post("/api/intel/fused", json={"ip_address": "185.220.101.5"})
    assert resp.status_code == 200
    d = resp.json()
    assert d["fused_score"] is not None
    assert 0.0 <= d["fused_score"] <= 100.0
    assert d["severity"] in ("Low", "Medium", "High", "Critical")
    assert d["mitre_attack"]["technique_id"].startswith("T")
    assert "iptables" in d["firewall_commands"]
    assert len(d["score_breakdown"]) >= 2


def test_csv_upload_and_download():
    sample_csv = config.BASE_DIR / "data" / "sample_flows.csv"
    lines = sample_csv.read_text(encoding="utf-8").splitlines()[:6]
    payload = "\n".join(lines).encode("utf-8")

    client = TestClient(app)
    resp = client.post("/api/analyze/upload", files={"file": ("test_flows.csv", payload, "text/csv")})
    assert resp.status_code == 200
    d = resp.json()
    assert d["rows_analyzed"] == 5
    assert "class_summary" in d
    assert d["download_url"].startswith("/api/analyze/upload/download/")

    dl = client.get(d["download_url"])
    assert dl.status_code == 200
    assert "predicted_class" in dl.text

    # Invalid CSV columns -> 422 friendly error
    bad = client.post("/api/analyze/upload", files={"file": ("bad.csv", b"foo,bar\n1,2\n", "text/csv")})
    assert bad.status_code == 422


def test_alert_triage_false_positive_feedback_and_export():
    client = TestClient(app)
    alerts_resp = client.get("/alerts?limit=5")
    assert alerts_resp.status_code == 200
    alerts = alerts_resp.json()["alerts"]
    if not alerts:
        return

    aid = alerts[0]["id"]
    triage = client.patch(f"/soc/alerts/{aid}/status?status=FALSE_POSITIVE&analyst_note=Verified+benign+scanner")
    assert triage.status_code == 200
    assert triage.json()["status"] == "FALSE_POSITIVE"

    filtered = client.get("/alerts?status=FALSE_POSITIVE&limit=5")
    assert filtered.status_code == 200
    assert any(a["id"] == aid for a in filtered.json()["alerts"])

    exp = client.get("/api/feedback/export")
    assert exp.status_code == 200
    assert "text/csv" in exp.headers.get("content-type", "")
    assert "Verified benign scanner" in exp.text


def test_incident_pdf_report_endpoint():
    mock_intel = {
        "ip_address": "185.220.101.5",
        "abuseipdb": {"available": True, "status": "SUCCESS", "abuse_confidence_score": 50, "total_reports": 10},
        "virustotal": {"available": False, "status": "NOT_CONFIGURED"},
    }
    client = TestClient(app)
    with patch("backend.app.services.fused_risk.analyze_ip_threat", new=AsyncMock(return_value=mock_intel)):
        resp = client.get("/api/reports/incident/185.220.101.5")
    assert resp.status_code == 200
    assert "application/pdf" in resp.headers.get("content-type", "")
    assert resp.content.startswith(b"%PDF")
