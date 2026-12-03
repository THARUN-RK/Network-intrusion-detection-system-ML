# Hybrid AI-Powered NIDS & IP Threat Intelligence SOC

A dual-engine Network Intrusion Detection System (NIDS) and Security Operations Center (SOC) combining a **71-feature multiclass RBF SVM classifier** trained on CIC-IDS2017 (**Engine A**) with **VirusTotal v3 + AbuseIPDB v2 threat intelligence** (**Engine B**), served via **FastAPI** and a single-page HTML/JS SOC dashboard.

- **Live Demo**: https://network-intrusion-detection-system-ml.onrender.com/
- **Model Version**: `svm-rbf-cicids2017-v2.1`

---

## Architecture

```mermaid
flowchart LR
    A["Network Flow / CSV Upload / Replay Simulator"] --> B["71-Feature Sanitizer + Imputer + StandardScaler"]
    B --> C["Engine A: Multiclass RBF SVC (10 Classes)"]
    B --> D["Zero-Day Layer: IsolationForest (BENIGN only)"]
    C --> E["Fused Risk Engine (/api/intel/fused)"]
    F["Engine B: VirusTotal v3 + AbuseIPDB v2 (24h LRU Cache)"] --> E
    C --> G["Live Error Counter (WebSocket /ws/alerts)"]
    E --> H["FastAPI SOC Dashboard + PDF Incident Report"]
```

- **Strict Separation of Concerns**: IP addresses are **never** passed as ML features to Engine A. Engine A inspects only the 71 CIC-IDS2017 statistical flow features; Engine B evaluates public IP reputation.
- **Honest Replay Labeling**: The live simulator replays held-out CIC-IDS2017 test flows and is explicitly labeled as a replay simulation. Scapy (`monitoring/`) is provided as a bare-metal reference architecture (inactive on cloud containers).

---

## Real Held-Out Evaluation Results (`metrics.json`)

Computed strictly on **3,000 held-out test flows** (`12,000` training flows, `71` features, `random_state=42`):

| Metric | Value |
|---|---|
| **Overall Accuracy** | **98.40%** (`2,952 / 3,000` correct) |
| **Error Rate** | **1.60%** (`48` misclassified flows, exported in `misclassified_flows.csv`) |
| **Macro F1-Score** | **97.59%** |
| **Macro Precision / Recall** | **96.23% / 99.19%** |
| **Stratified 3-Fold CV (Train)** | Accuracy `98.17% ± 0.09%` • Macro-F1 `97.23% ± 0.16%` |
| **Single-Row Inference Latency** | `0.892 ms` mean • `1.801 ms` p95 |
| **Attack Brier Score** | Baseline SVC `0.00689` • `CalibratedClassifierCV` `0.01258` |

### Multi-Model Comparison (Identical Split & 71 Features)

| Model | Accuracy | Macro-F1 | Mean Latency | Serialized Size |
|---|---|---|---|---|
| **SVC (RBF Baseline)** | 98.40% | 97.59% | 0.770 ms | 361.3 KB |
| **Random Forest (100 trees)** | 99.43% | 99.16% | 25.804 ms | 425.4 KB |
| **XGBoost** | 99.77% | 99.61% | 1.770 ms | 183.9 KB |
| **MLP Neural Net (64, 32)** | 99.23% | 98.61% | 0.660 ms | 164.7 KB |

---

## Setup & Running Locally

```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env   # Add VIRUSTOTAL_API_KEY and ABUSEIPDB_API_KEY

# Optional: regenerate model, metrics.json, Phase 2 comparisons, and 48-flow error analysis
python train_and_evaluate.py
python phase2_ml_suite.py
python error_analysis.py
python verify_metrics.py

# Start FastAPI SOC Dashboard
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

*Development hardware reference: Tested on Intel Core i3-1215U / 8 GB RAM / Windows 11 and deployed on Render Free Tier (512 MB RAM, single Uvicorn worker).*

---

## Key API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Service health, `model_version`, simulator status |
| `POST` | `/predict`, `/predict/batch` | Single & batch 71-feature SVM classification |
| `POST` | `/api/explain` | Lazy-loaded Top-5 feature attribution for a flow |
| `GET` | `/api/metrics` | Real held-out test metrics, CV, calibration & comparison |
| `GET` / `POST` | `/api/metrics/live`, `/api/metrics/live/evaluate` | Real-time labelled vs. unlabelled WebSocket tracker |
| `GET` | `/api/error-analysis`, `/api/error-analysis/download` | 48 misclassified flows investigation & CSV export |
| `POST` | `/api/intel/ip/check` | Engine B VirusTotal v3 + AbuseIPDB v2 lookup |
| `POST` | `/api/intel/analyzer/ip` | Engine A IP flow analyzer + MITRE + timeline/port charts |
| `POST` | `/api/intel/fused` | Fused Risk Engine (Engine A + Engine B + firewall rules) |
| `POST` | `/api/analyze/upload` | Batch CSV upload (5 MB / 500-row cap) + results CSV |
| `PATCH` | `/soc/alerts/{id}/status` | Alert triage (`NEW`/`INVESTIGATING`/`FALSE_POSITIVE`/`RESOLVED`) |
| `GET` | `/api/feedback/export` | Export analyst false-positive feedback CSV for retraining |
| `GET` | `/api/reports/incident/{ip}` | One-click PDF Incident Report |

---

## Limitations & Future Work
- **512 MB Cloud Memory Limit**: Heavy explainers (`shap_background.joblib`) and `isolation_forest.pkl` are lazy-loaded; CSV uploads are capped at 5 MB / 500 rows.
- **No Raw Packet Sniffing in Cloud**: Render hosts sit behind a reverse proxy; `monitoring/` Scapy capture is intended for bare-metal/local deployment.
- **Future Work**: Cross-dataset evaluation on CSE-CIC-IDS2018 / UNSW-NB15 and automated retraining pipeline from exported `analyst_feedback` records.
