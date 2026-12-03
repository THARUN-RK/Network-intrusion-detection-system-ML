"""
FastAPI Routes: Real-Time SOC Live Endpoints (/api/stats, /api/timeseries, /api/stream)
"""

import json
import asyncio
import logging
from typing import Dict, Any, List, Optional
from pathlib import Path
from fastapi import APIRouter, Request, Query, HTTPException, Body, UploadFile, File, Depends
from fastapi.responses import StreamingResponse, FileResponse, Response

import database
from backend.app.stream_manager import stream_broadcaster
from backend.app import simulator
from backend.app.live_eval_tracker import live_eval_tracker
from backend.app.security import enforce_rate_limit, verify_optional_api_key
from backend.app.services.explainability import explain_single_flow
from backend.app.websocket_manager import ws_manager
import predict

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["Live Real-Time SOC"])

# Static cybersecurity taxonomy metadata per class (zero performance numbers)
CLASS_STATIC_METADATA: Dict[str, Dict[str, str]] = {
    "BENIGN": {"category_type": "Normal Traffic", "severity": "SAFE"},
    "DDoS": {"category_type": "Volumetric Flood", "severity": "CRITICAL"},
    "DoS": {"category_type": "Resource Exhaustion", "severity": "HIGH"},
    "PortScan": {"category_type": "Reconnaissance", "severity": "MEDIUM"},
    "Bot": {"category_type": "Command & Control", "severity": "HIGH"},
    "FTP-Patator": {"category_type": "Brute Force Credential", "severity": "MEDIUM"},
    "SSH-Patator": {"category_type": "SSH Password Cracking", "severity": "HIGH"},
    "Web Attack": {"category_type": "SQLi / XSS Injection", "severity": "HIGH"},
    "Infiltration": {"category_type": "Privilege Escalation", "severity": "CRITICAL"},
    "Heartbleed": {"category_type": "TLS Buffer Over-read", "severity": "CRITICAL"},
}


@router.get("/metrics")
def get_real_metrics():
    """
    Reads real held-out test evaluation metrics directly from metrics.json.
    Returns 404 if metrics.json is missing; never fabricates default values.
    """
    root_dir = Path(__file__).resolve().parent.parent.parent.parent
    metrics_file = root_dir / "metrics.json"
    if not metrics_file.exists():
        raise HTTPException(
            status_code=404,
            detail="metrics.json not found. Run train_and_evaluate.py to generate real evaluation metrics.",
        )
    try:
        with open(metrics_file, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except Exception as exc:
        logger.error(f"Failed to read metrics.json: {exc}")
        raise HTTPException(status_code=500, detail=f"Failed to parse metrics.json: {exc}")

    payload["class_metadata"] = CLASS_STATIC_METADATA
    return payload


@router.post("/explain")
def explain_flow_endpoint(payload: Dict[str, Any] = Body(...)):
    """
    Lazy-loaded local feature attribution for any single flow.
    Returns top 5 features pushing toward the predicted class.
    """
    features = payload.get("features") if isinstance(payload.get("features"), dict) else payload
    if not isinstance(features, dict) or not features:
        raise HTTPException(status_code=400, detail="Flow feature dictionary required.")
    return explain_single_flow(features, top_k=5)


_upload_results_cache: Dict[str, str] = {}
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_UPLOAD_ROWS = 500


@router.post("/analyze/upload", dependencies=[Depends(verify_optional_api_key), Depends(enforce_rate_limit)])
async def analyze_uploaded_csv(file: UploadFile = File(...)):
    """
    Accepts a CICFlowMeter-style CSV upload (capped at 5 MB and 500 rows for 512 MB RAM safety),
    validates columns, runs batch SVM classification, and returns summary + downloadable CSV link.
    """
    import io
    import uuid
    import pandas as pd

    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a valid .csv file.")

    raw_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="CSV file exceeds 5 MB limit for 512 MB cloud deployment.")

    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV file: {exc}")

    if df.empty:
        raise HTTPException(status_code=400, detail="Uploaded CSV contains 0 rows.")

    df.columns = [str(c).strip() for c in df.columns]
    predictor = predict.get_predictor()
    expected = set(predictor.expected_features)
    present = set(df.columns)
    missing_cols = sorted(expected - present)
    extra_cols = sorted(present - expected - {"Label", "label", "Flow ID", "Source IP", "Destination IP"})

    if len(missing_cols) == len(expected):
        raise HTTPException(
            status_code=422,
            detail=f"No CIC-IDS2017 feature columns matched. Missing expected features such as: {', '.join(missing_cols[:5])}.",
        )

    capped = len(df) > MAX_UPLOAD_ROWS
    df_proc = df.head(MAX_UPLOAD_ROWS).copy()
    preds = predictor.predict_batch(df_proc, log_to_db=False)

    summary: Dict[str, int] = {}
    for p in preds:
        cls_name = p["prediction"]
        summary[cls_name] = summary.get(cls_name, 0) + 1

    out_df = df_proc.copy()
    out_df["predicted_class"] = [p["prediction"] for p in preds]
    out_df["predicted_probability_pct"] = [p["confidence"] for p in preds]
    out_df["severity"] = [database.map_severity(p["prediction"], p["confidence"], p.get("is_anomaly", False)) for p in preds]
    out_df["status"] = [p["status"] for p in preds]

    job_id = str(uuid.uuid4())[:12]
    if len(_upload_results_cache) >= 5:
        _upload_results_cache.pop(next(iter(_upload_results_cache)))
    _upload_results_cache[job_id] = out_df.to_csv(index=False)

    return {
        "job_id": job_id,
        "filename": file.filename,
        "total_rows_uploaded": int(len(df)),
        "rows_analyzed": int(len(df_proc)),
        "capped_at_500": capped,
        "missing_columns_filled_with_zero": missing_cols[:15],
        "missing_columns_count": len(missing_cols),
        "extra_columns_ignored": extra_cols[:15],
        "class_summary": summary,
        "predictions": preds[:50],
        "download_url": f"/api/analyze/upload/download/{job_id}",
    }


@router.get("/analyze/upload/download/{job_id}")
def download_uploaded_results(job_id: str):
    """Downloads batch prediction results CSV for an uploaded flow file."""
    csv_text = _upload_results_cache.get(job_id)
    if csv_text is None:
        raise HTTPException(status_code=404, detail="Upload results expired or not found.")
    return Response(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=nids_upload_results_{job_id}.csv"},
    )


@router.get("/feedback/export")
def export_analyst_feedback():
    """Exports analyst false-positive feedback records as CSV for model retraining."""
    import csv
    import io
    rows = database.get_analyst_feedback_rows(limit=1000)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["id", "alert_id", "prediction_id", "source_ip", "destination_ip", "predicted_label", "corrected_label", "analyst_note", "created_at", "features_json"])
    for r in rows:
        writer.writerow([
            r["id"], r["alert_id"], r["prediction_id"], r["source_ip"], r["destination_ip"],
            r["predicted_label"], r["corrected_label"], r["analyst_note"], r["created_at"], r["features_json"],
        ])
    return Response(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=analyst_false_positive_feedback.csv"},
    )


@router.get("/reports/incident/{ip_address}")
async def generate_ip_incident_pdf(ip_address: str):
    """Generates a one-click PDF Incident Report for a specific IP (fused verdict, flows, SHAP, threat intel, MITRE)."""
    from backend.app.services.fused_risk import compute_fused_ip_verdict
    from backend.app.services.ip_flow_analyzer import analyze_ip_network_attacks
    from reportlab.lib.pagesizes import letter
    from reportlab.lib import colors
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from reportlab.lib.styles import getSampleStyleSheet
    import io

    fused = await compute_fused_ip_verdict(ip_address)
    if not fused.get("validation", {}).get("is_valid"):
        raise HTTPException(status_code=422, detail=fused.get("reason", "Invalid IP address."))

    eng_a = analyze_ip_network_attacks(fused["ip_address"])
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter)
    styles = getSampleStyleSheet()
    story = [
        Paragraph(f"NIDS SOC Incident Report — {fused['ip_address']}", styles["Title"]),
        Spacer(1, 10),
        Paragraph(f"<b>Fused Risk Score:</b> {fused['fused_score'] if fused['fused_score'] is not None else 'N/A'} / 100 | <b>Severity:</b> {fused['severity']}", styles["Normal"]),
        Paragraph(f"<b>Dominant Attack:</b> {fused['dominant_attack_class']} | <b>MITRE ATT&CK:</b> {fused['mitre_attack']['technique_id']} ({fused['mitre_attack']['technique_name']})", styles["Normal"]),
        Paragraph(f"<b>Summary Reason:</b> {fused['reason']}", styles["Normal"]),
        Paragraph(f"<b>Recommended Action:</b> {fused['recommended_action']}", styles["Normal"]),
        Spacer(1, 10),
        Paragraph(f"<b>Firewall Rules (Display Only):</b><br/>{fused['firewall_commands']['iptables']}<br/>{fused['firewall_commands']['ufw']}", styles["Normal"]),
        Spacer(1, 12),
    ]

    if eng_a.get("has_data") and eng_a.get("flow_records"):
        story.append(Paragraph("Observed SVM Flow Sample (Top 10)", styles["Heading2"]))
        tbl_data = [["#", "Dest Port", "Predicted Class", "MITRE", "Confidence"]]
        for fr in eng_a["flow_records"][:10]:
            tbl_data.append([str(fr["flow_index"]), str(fr["destination_port"]), fr["predicted_class"], fr.get("mitre_technique", "N/A"), f"{fr['confidence']}%"])
        t = Table(tbl_data)
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("GRID", (0, 0), (-1, -1), 0.5, colors.grey)]))
        story.append(t)
        story.append(Spacer(1, 10))

        first_fr = eng_a["flow_records"][0]
        exp = explain_single_flow({"Destination Port": first_fr["destination_port"], "Flow Duration": first_fr["flow_duration"] * 1e6}, top_k=5)
        story.append(Paragraph(f"Top Feature Attributions ({exp['predicted_class']})", styles["Heading2"]))
        for tf in exp.get("top_features", []):
            story.append(Paragraph(f"• {tf['feature']} = {tf['value']} (contribution: {tf['contribution']:+.4f})", styles["Normal"]))

    doc.build(story)
    return Response(
        content=buf.getvalue(),
        media_type="application/pdf",
        headers={"Content-Disposition": f"attachment; filename=incident_report_{fused['ip_address']}.pdf"},
    )


@router.get("/metrics/live")
def get_live_evaluation_metrics():
    """Returns real-time ground-truth vs prediction accuracy and error count for live simulated flows."""
    simulator.traffic_simulator.catch_up_sync()
    return live_eval_tracker.get_snapshot()


@router.post("/metrics/live/evaluate")
async def evaluate_live_flow(payload: Dict[str, Any] = Body(...)):
    """
    Processes a single flow through the preserved SVC pipeline.
    - If `actual_label` is provided: compares actual vs predicted, updates live accuracy/error
      counters, and broadcasts LIVE_EVAL_UPDATE / LIVE_MISCLASSIFICATION over WebSocket.
    - If `actual_label` is omitted/empty: treats as ordinary unlabelled live traffic and tracks
      attacks separately without ever counting it as a model error.
    """
    features = payload.get("features")
    if not isinstance(features, dict) or not features:
        raise HTTPException(status_code=400, detail="Request body must include non-empty 'features' dict.")

    actual_label = payload.get("actual_label")
    src_ip = payload.get("source_ip")
    dst_ip = payload.get("destination_ip")

    predictor = predict.get_predictor()
    result = predictor.predict_single_flow(
        features,
        source_ip=src_ip,
        destination_ip=dst_ip,
        log_to_db=True,
    )

    if actual_label is not None and str(actual_label).strip() != "":
        outcome = live_eval_tracker.record_labelled_flow(
            actual_label=str(actual_label).strip(),
            predicted_label=str(result.get("prediction", "Unknown")),
            confidence=float(result.get("confidence", 0.0)),
            source_ip=src_ip,
            destination_ip=dst_ip,
            source="live_labelled_api",
        )
        await ws_manager.broadcast_event("LIVE_EVAL_UPDATE", outcome["snapshot"])
        if outcome["is_error"] and outcome["error_record"]:
            await ws_manager.broadcast_event("LIVE_MISCLASSIFICATION", outcome["error_record"])
        return {
            "labelled": True,
            "prediction": result,
            "is_error": outcome["is_error"],
            "error_record": outcome["error_record"],
            "live_metrics": outcome["snapshot"],
        }

    snapshot = live_eval_tracker.record_unlabelled_flow(
        predicted_label=str(result.get("prediction", "Unknown")),
        status=str(result.get("status", "SAFE")),
    )
    await ws_manager.broadcast_event("LIVE_EVAL_UPDATE", snapshot)
    return {
        "labelled": False,
        "prediction": result,
        "is_error": False,
        "live_metrics": snapshot,
    }


@router.get("/error-analysis")
def get_error_analysis(
    category: Optional[str] = Query(None, description="Filter by class (e.g. BENIGN, Bot, SSH-Patator, Web Attack)"),
    match_mode: str = Query("either", pattern="^(either|actual|predicted)$"),
):
    """
    Returns verified misclassified flow analysis (48 held-out test errors),
    feature-level divergence statistics, diagnostic explanations, and data integrity audit.
    """
    root_dir = Path(__file__).resolve().parent.parent.parent.parent
    report_file = root_dir / "error_analysis_report.json"
    if not report_file.exists():
        raise HTTPException(
            status_code=404,
            detail="error_analysis_report.json not found. Run error_analysis.py to generate verified error analysis.",
        )
    try:
        with open(report_file, "r", encoding="utf-8") as f:
            report = json.load(f)
    except Exception as exc:
        logger.error(f"Failed to read error_analysis_report.json: {exc}")
        raise HTTPException(status_code=500, detail=f"Failed to parse error_analysis_report.json: {exc}")

    records = report.get("records", [])
    if len(records) != 48 or report.get("misclassified_records_count") != 48:
        raise HTTPException(
            status_code=409,
            detail=f"Error analysis verification failed: expected 48 misclassified records, found {len(records)}.",
        )

    if category and category.upper() != "ALL":
        cat_norm = category.strip()
        if match_mode == "actual":
            filtered = [r for r in records if r.get("actual_label") == cat_norm]
        elif match_mode == "predicted":
            filtered = [r for r in records if r.get("predicted_label") == cat_norm]
        else:
            filtered = [
                r for r in records
                if r.get("actual_label") == cat_norm or r.get("predicted_label") == cat_norm
            ]
        report = dict(report)
        report["filtered_records_count"] = len(filtered)
        report["records"] = filtered
    else:
        report = dict(report)
        report["filtered_records_count"] = len(records)

    return report


@router.get("/error-analysis/download")
def download_misclassified_flows_csv():
    """Downloads misclassified_flows.csv containing all 48 misclassified records and 71 features."""
    root_dir = Path(__file__).resolve().parent.parent.parent.parent
    csv_file = root_dir / "misclassified_flows.csv"
    if not csv_file.exists():
        raise HTTPException(
            status_code=404,
            detail="misclassified_flows.csv not found. Run error_analysis.py first.",
        )
    return FileResponse(
        path=csv_file,
        media_type="text/csv",
        filename="misclassified_flows.csv",
    )


@router.get("/stats")
def get_live_soc_stats(window_minutes: int = Query(5, ge=1, le=60)):
    """
    Returns real-time aggregated metrics: total flows, benign count, attack count,
    detection percentage, flows per minute, trend, and attack class counts in the last 5 minutes.
    """
    try:
        simulator.traffic_simulator.catch_up_sync()
        return database.get_live_stats(window_minutes=window_minutes)
    except Exception as e:
        logger.error(f"Error fetching live stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/timeseries")
def get_live_soc_timeseries(window_minutes: int = Query(30, ge=5, le=120)):
    """
    Returns minute-by-minute breakdown of total, benign, and attack flows for the last 30 minutes.
    """
    try:
        simulator.traffic_simulator.catch_up_sync()
        return database.get_timeseries_stats(window_minutes=window_minutes)
    except Exception as e:
        logger.error(f"Error fetching timeseries stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/stream")
async def sse_event_stream(request: Request):
    """
    Server-Sent Events (SSE) stream broadcasting live flow predictions and threat alerts.
    Gracefully disconnects when the client closes the connection.
    """
    async def event_generator():
        client_queue = stream_broadcaster.subscribe()
        try:
            # Send immediate connection handshake
            yield f"event: connected\ndata: {json.dumps({'status': 'connected', 'simulator': simulator.SIMULATOR_ENABLED})}\n\n"
            
            while True:
                if await request.is_disconnected():
                    break
                try:
                    # Wait up to 10 seconds for next event, else send keepalive heartbeat
                    msg = await asyncio.wait_for(client_queue.get(), timeout=10.0)
                    yield f"event: {msg['type']}\ndata: {json.dumps(msg['data'])}\n\n"
                except asyncio.TimeoutError:
                    yield ": heartbeat\n\n"
        except asyncio.CancelledError:
            pass
        finally:
            stream_broadcaster.unsubscribe(client_queue)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )


@router.post("/simulator/toggle")
def toggle_simulator(enabled: Optional[bool] = None):
    """Dynamically enables or disables the background traffic simulator."""
    if enabled is None:
        simulator.SIMULATOR_ENABLED = not simulator.SIMULATOR_ENABLED
    else:
        simulator.SIMULATOR_ENABLED = enabled
    return {"simulator_enabled": simulator.SIMULATOR_ENABLED}


@router.get("/model-metrics")
def get_model_evaluation_metrics():
    """
    Returns authentic, verified evaluation metrics read directly from reports/evaluation_report.json
    or results/metrics.json. Never returns fabricated or invented values.
    """
    root_dir = Path(__file__).resolve().parent.parent.parent.parent
    report_file = root_dir / "reports" / "evaluation_report.json"
    results_file = root_dir / "results" / "metrics.json"

    metrics_data = None
    source_file = None

    if report_file.exists():
        try:
            with open(report_file, "r", encoding="utf-8") as f:
                metrics_data = json.load(f)
                source_file = "reports/evaluation_report.json"
        except Exception as e:
            logger.warning(f"Failed to parse {report_file}: {e}")

    if not metrics_data and results_file.exists():
        try:
            with open(results_file, "r", encoding="utf-8") as f:
                metrics_data = json.load(f)
                source_file = "results/metrics.json"
        except Exception as e:
            logger.warning(f"Failed to parse {results_file}: {e}")

    if not metrics_data:
        return {
            "available": False,
            "message": "Evaluation results not available"
        }

    predictor = predict.get_predictor()
    meta = predictor.metadata
    accuracy = metrics_data.get("accuracy")
    error_percentage = round((1.0 - float(accuracy)) * 100.0, 2) if accuracy is not None else None

    return {
        "available": True,
        "source_file": source_file,
        "model_type": meta.get("model_type", "Support Vector Machine"),
        "kernel": meta.get("kernel", "rbf"),
        "dataset": "CIC-IDS2017 Benchmark",
        "feature_count": meta.get("feature_count", len(predictor.expected_features)),
        "accuracy": accuracy,
        "error_percentage": error_percentage,
        "macro_precision": metrics_data.get("macro_precision"),
        "macro_recall": metrics_data.get("macro_recall"),
        "macro_f1_score": metrics_data.get("macro_f1_score"),
        "weighted_f1_score": metrics_data.get("weighted_f1_score"),
        "macro_pr_auc": metrics_data.get("macro_pr_auc"),
        "prediction_latency_ms": metrics_data.get("prediction_latency_ms_per_record"),
        "total_test_samples": metrics_data.get("total_test_samples"),
        "classes": metrics_data.get("classes", predictor.classes),
        "per_class_metrics": metrics_data.get("per_class_metrics", {})
    }


@router.get("/model-report")
def download_model_report():
    """Returns the genuine evaluation report JSON file."""
    root_dir = Path(__file__).resolve().parent.parent.parent.parent
    report_file = root_dir / "reports" / "evaluation_report.json"
    if not report_file.exists():
        raise HTTPException(status_code=404, detail="Evaluation results not available")
    return FileResponse(report_file, media_type="application/json", filename="evaluation_report.json")

