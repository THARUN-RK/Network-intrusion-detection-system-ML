"""
Phase 2 ML & Evaluation Suite (Leakage-Free, Real Measurements Only)

Computes and persists to metrics.json:
1. CIC-IDS2017 Data Quality & Class Distribution Audit
2. Class Imbalance Comparison (Unweighted SVC vs class_weight='balanced' vs SMOTE on train split only)
3. Model Comparison (SVC RBF baseline vs Random Forest vs XGBoost vs MLP)
4. Stratified K-Fold Cross-Validation (mean +/- std)
5. Per-Class ROC-AUC & PR-AUC + Normalized Confusion Matrix
6. Probability Calibration (CalibratedClassifierCV Brier Score & Reliability Curve bins)
7. Zero-Day Isolation Forest trained strictly on BENIGN training flows -> models/isolation_forest.pkl
8. Compact SHAP background sample -> models/shap_background.joblib
"""

import io
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import label_binarize
from sklearn.svm import SVC

import config
import preprocessing

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

METRICS_PATH = config.BASE_DIR / "metrics.json"
ISOLATION_FOREST_PATH = config.MODELS_DIR / "isolation_forest.pkl"
SHAP_BACKGROUND_PATH = config.MODELS_DIR / "shap_background.joblib"


def _measure_latency(model: Any, X_test: pd.DataFrame, n_samples: int = 200) -> Dict[str, float]:
    rng = np.random.default_rng(42)
    n = min(n_samples, len(X_test))
    idx = rng.choice(len(X_test), size=n, replace=False)
    for i in range(min(3, len(X_test))):
        _ = model.predict(X_test.iloc[[i]])
    times_ms = []
    for i in idx:
        row = X_test.iloc[[int(i)]]
        t0 = time.perf_counter()
        _ = model.predict(row)
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
    }


def _model_size_kb(model: Any) -> float:
    buf = io.BytesIO()
    joblib.dump(model, buf, compress=3)
    return round(len(buf.getvalue()) / 1024.0, 2)


def run_phase2_suite() -> Dict[str, Any]:
    logger.info("Loading and cleaning dataset for Phase 2 ML suite...")
    raw_df = preprocessing.load_raw_dataset()
    X_raw, y_raw = preprocessing.preprocess_dataframe(raw_df)
    X_clean, y_clean, audit_stats = preprocessing.clean_features_and_labels(
        X_raw, y_raw, drop_inf_nan=True, drop_duplicates=True
    )

    X_train_full, X_test, y_train_full, y_test, _ = preprocessing.stratified_clean_split(
        X_clean, y_clean, test_size=config.TEST_SPLIT_RATIO, random_state=42
    )
    if len(X_train_full) > config.SVM_TRAIN_SAMPLE_SIZE:
        X_train, y_train = preprocessing.get_stratified_sample(
            X_train_full, y_train_full, max_samples=config.SVM_TRAIN_SAMPLE_SIZE, random_state=42
        )
    else:
        X_train, y_train = X_train_full, y_train_full

    classes = sorted(list(y_train.unique()))
    class_dist = {str(k): int(v) for k, v in y_clean.value_counts().items()}

    # 1. Load preserved SVC baseline
    svc_baseline = joblib.load(config.MODEL_PATH)
    svc_classes = [str(c) for c in svc_baseline.classes_]

    # 2. Class Imbalance Comparison (train split only)
    logger.info("Running class imbalance study (Unweighted vs Balanced vs SMOTE)...")
    focus_classes = ["Bot", "SSH-Patator", "Web Attack"]
    imbalance_results: List[Dict[str, Any]] = []

    # 2a. Unweighted SVC
    unweighted_pipe = Pipeline([
        ("preprocessor", preprocessing.build_feature_pipeline()),
        ("classifier", SVC(kernel="rbf", C=10, gamma=0.01, class_weight=None, probability=False, random_state=42)),
    ])
    unweighted_pipe.fit(X_train, y_train)
    uw_pred = unweighted_pipe.predict(X_test)
    uw_f1_per = dict(zip(svc_classes, f1_score(y_test, uw_pred, labels=svc_classes, average=None, zero_division=0)))
    imbalance_results.append({
        "strategy": "Unweighted SVC",
        "macro_f1": round(float(f1_score(y_test, uw_pred, average="macro", zero_division=0)), 4),
        "focus_f1": {c: round(float(uw_f1_per.get(c, 0.0)), 4) for c in focus_classes},
    })

    # 2b. Balanced SVC (current baseline)
    bal_pred = svc_baseline.predict(X_test)
    bal_f1_per = dict(zip(svc_classes, f1_score(y_test, bal_pred, labels=svc_classes, average=None, zero_division=0)))
    imbalance_results.append({
        "strategy": "SVC (class_weight='balanced')",
        "macro_f1": round(float(f1_score(y_test, bal_pred, average="macro", zero_division=0)), 4),
        "focus_f1": {c: round(float(bal_f1_per.get(c, 0.0)), 4) for c in focus_classes},
    })

    # 2c. SMOTE + SVC on train split only (if imblearn installed)
    try:
        from imblearn.over_sampling import SMOTE
        prep_only = preprocessing.build_feature_pipeline()
        X_tr_scaled = prep_only.fit_transform(X_train)
        X_te_scaled = prep_only.transform(X_test)
        smote = SMOTE(random_state=42)
        X_tr_sm, y_tr_sm = smote.fit_resample(X_tr_scaled, y_train)
        sm_svc = SVC(kernel="rbf", C=10, gamma=0.01, probability=False, random_state=42)
        sm_svc.fit(X_tr_sm, y_tr_sm)
        sm_pred = sm_svc.predict(X_te_scaled)
        sm_f1_per = dict(zip(svc_classes, f1_score(y_test, sm_pred, labels=svc_classes, average=None, zero_division=0)))
        imbalance_results.append({
            "strategy": "SMOTE + SVC (train split only)",
            "macro_f1": round(float(f1_score(y_test, sm_pred, average="macro", zero_division=0)), 4),
            "focus_f1": {c: round(float(sm_f1_per.get(c, 0.0)), 4) for c in focus_classes},
        })
    except Exception as exc:
        logger.warning(f"SMOTE comparison skipped: {exc}")

    # 3. Model Comparison (SVC vs Random Forest vs XGBoost vs MLP)
    logger.info("Running multi-model comparison on identical train/test split...")
    comparison_models: List[Dict[str, Any]] = []

    def _eval_model(name: str, est: Any, y_pred_arr: np.ndarray, lat: Dict[str, float], size_kb: float, note: str):
        p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(y_test, y_pred_arr, average="macro", zero_division=0)
        comparison_models.append({
            "model": name,
            "accuracy": round(float(accuracy_score(y_test, y_pred_arr)), 4),
            "macro_f1": round(float(f1_mac), 4),
            "macro_precision": round(float(p_mac), 4),
            "macro_recall": round(float(r_mac), 4),
            "latency_ms_mean": lat["mean"],
            "latency_ms_p95": lat["p95"],
            "model_size_kb": size_kb,
            "notes": note,
        })

    # Baseline SVC
    svc_lat = _measure_latency(svc_baseline, X_test, n_samples=200)
    svc_size = round(config.MODEL_PATH.stat().st_size / 1024.0, 2)
    _eval_model("SVC (RBF Baseline)", svc_baseline, bal_pred, svc_lat, svc_size, "Baseline engine; compact & smooth RBF margins")

    # Random Forest
    rf_pipe = Pipeline([
        ("preprocessor", preprocessing.build_feature_pipeline()),
        ("classifier", RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42, n_jobs=2)),
    ])
    rf_pipe.fit(X_train, y_train)
    _eval_model("Random Forest (100 trees)", rf_pipe, rf_pipe.predict(X_test), _measure_latency(rf_pipe, X_test), _model_size_kb(rf_pipe), "High accuracy on tabular splits; larger memory footprint")

    # XGBoost (encode labels internally)
    try:
        from xgboost import XGBClassifier
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        y_tr_enc = le.fit_transform(y_train)
        xgb_pipe = Pipeline([
            ("preprocessor", preprocessing.build_feature_pipeline()),
            ("classifier", XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42, n_jobs=2, eval_metric="mlogloss")),
        ])
        xgb_pipe.fit(X_train, y_tr_enc)
        xgb_pred = le.inverse_transform(xgb_pipe.predict(X_test))
        _eval_model("XGBoost", xgb_pipe, xgb_pred, _measure_latency(xgb_pipe, X_test), _model_size_kb(xgb_pipe), "Strong boosted trees; requires label encoder & extra dependency")
    except Exception as exc:
        logger.warning(f"XGBoost comparison skipped: {exc}")

    # Small MLP
    mlp_pipe = Pipeline([
        ("preprocessor", preprocessing.build_feature_pipeline()),
        ("classifier", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=60, early_stopping=True, random_state=42)),
    ])
    mlp_pipe.fit(X_train, y_train)
    _eval_model("MLP Neural Net (64,32)", mlp_pipe, mlp_pipe.predict(X_test), _measure_latency(mlp_pipe, X_test), _model_size_kb(mlp_pipe), "Fast inference; sensitive to rare class counts without oversampling")

    # 4. Stratified 3-Fold Cross-Validation on Training Split
    logger.info("Running 3-fold stratified CV on SVC baseline...")
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    cv_pipe = Pipeline([
        ("preprocessor", preprocessing.build_feature_pipeline()),
        ("classifier", SVC(kernel="rbf", C=10, gamma=0.01, class_weight="balanced", probability=False, random_state=42)),
    ])
    cv_res = cross_validate(cv_pipe, X_train, y_train, cv=cv, scoring=["accuracy", "f1_macro"], n_jobs=2)
    cv_summary = {
        "n_splits": 3,
        "accuracy_mean": round(float(np.mean(cv_res["test_accuracy"])), 4),
        "accuracy_std": round(float(np.std(cv_res["test_accuracy"])), 4),
        "macro_f1_mean": round(float(np.mean(cv_res["test_f1_macro"])), 4),
        "macro_f1_std": round(float(np.std(cv_res["test_f1_macro"])), 4),
    }

    # 5. Per-Class ROC-AUC & PR-AUC + Normalized Confusion Matrix
    y_proba = svc_baseline.predict_proba(X_test)
    y_test_bin = label_binarize(y_test, classes=svc_classes)
    per_class_curves: Dict[str, Dict[str, float]] = {}
    for i, cls_name in enumerate(svc_classes):
        try:
            roc_v = float(roc_auc_score(y_test_bin[:, i], y_proba[:, i]))
        except Exception:
            roc_v = 0.0
        try:
            pr_v = float(average_precision_score(y_test_bin[:, i], y_proba[:, i]))
        except Exception:
            pr_v = 0.0
        per_class_curves[cls_name] = {"roc_auc": round(roc_v, 4), "pr_auc": round(pr_v, 4)}

    cm_raw = confusion_matrix(y_test, bal_pred, labels=svc_classes)
    row_sums = cm_raw.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm_raw, np.where(row_sums == 0, 1, row_sums)).round(4).tolist()

    # 6. Probability Calibration (Brier score + Reliability bins for Attack vs BENIGN)
    logger.info("Evaluating probability calibration (CalibratedClassifierCV + Brier score)...")
    benign_idx = svc_classes.index("BENIGN")
    y_test_attack = (y_test.values != "BENIGN").astype(int)
    p_attack_baseline = 1.0 - y_proba[:, benign_idx]
    brier_baseline = round(float(brier_score_loss(y_test_attack, p_attack_baseline)), 5)

    cal_pipe = Pipeline([
        ("preprocessor", preprocessing.build_feature_pipeline()),
        ("classifier", CalibratedClassifierCV(
            SVC(kernel="rbf", C=10, gamma=0.01, class_weight="balanced", random_state=42),
            cv=3,
            method="sigmoid",
        )),
    ])
    cal_pipe.fit(X_train, y_train)
    cal_proba = cal_pipe.predict_proba(X_test)
    cal_benign_idx = list(cal_pipe.classes_).index("BENIGN")
    p_attack_cal = 1.0 - cal_proba[:, cal_benign_idx]
    brier_calibrated = round(float(brier_score_loss(y_test_attack, p_attack_cal)), 5)

    frac_pos, mean_pred = calibration_curve(y_test_attack, p_attack_baseline, n_bins=10, strategy="uniform")
    calibration_info = {
        "brier_score_baseline_attack": brier_baseline,
        "brier_score_calibrated_attack": brier_calibrated,
        "reliability_bins": [
            {"mean_predicted_prob": round(float(mp), 4), "fraction_of_positives": round(float(fp), 4)}
            for mp, fp in zip(mean_pred, frac_pos)
        ],
    }

    # 7. Zero-Day Isolation Forest (trained strictly on BENIGN training flows)
    logger.info("Training Isolation Forest on BENIGN training flows only...")
    X_train_benign = X_train.loc[y_train == "BENIGN"]
    prep_step = svc_baseline.named_steps["preprocessor"]
    X_benign_scaled = prep_step.transform(X_train_benign)
    iso_forest = IsolationForest(n_estimators=100, contamination=0.02, random_state=42, n_jobs=1)
    iso_forest.fit(X_benign_scaled)
    joblib.dump(iso_forest, ISOLATION_FOREST_PATH, compress=3)
    logger.info(f"Saved Isolation Forest to {ISOLATION_FOREST_PATH} ({ISOLATION_FOREST_PATH.stat().st_size / 1024:.1f} KB)")

    # 8. Compact SHAP background sample (50 stratified training rows)
    X_bg, _ = preprocessing.get_stratified_sample(X_train, y_train, max_samples=50)
    joblib.dump({
        "background_df": X_bg,
        "feature_means": X_train.mean().to_dict(),
        "feature_stds": X_train.std().replace(0, 1.0).to_dict(),
    }, SHAP_BACKGROUND_PATH, compress=3)
    logger.info(f"Saved compact explainability background to {SHAP_BACKGROUND_PATH}")

    # Merge into existing metrics.json cleanly (preserving all Phase 0/1 keys)
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics_data = json.load(f)

    for row in metrics_data.get("per_class", []):
        curves = per_class_curves.get(row["name"], {})
        row["roc_auc"] = curves.get("roc_auc")
        row["pr_auc"] = curves.get("pr_auc")

    metrics_data["confusion_matrix_normalized"] = cm_norm
    metrics_data["class_distribution"] = class_dist
    metrics_data["data_quality"] = {
        "known_cicids2017_issues": [
            "Flow ID / IPs / Timestamp columns can cause topological data leakage if included",
            "Infinite (inf/-inf) values in Flow Bytes/s and Flow Packets/s",
            "Duplicate feature rows across benign and attack captures",
            "Inconsistent label whitespace and encoding (e.g. 'Web Attack – XSS', 'Infilteration')",
        ],
        "cleaning_applied": audit_stats,
    }
    metrics_data["cv_summary"] = cv_summary
    metrics_data["imbalance_comparison"] = imbalance_results
    metrics_data["model_comparison"] = comparison_models
    metrics_data["calibration"] = calibration_info

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_data, f, indent=2)
    logger.info(f"Updated {METRICS_PATH} with Phase 2 metrics.")
    return metrics_data


if __name__ == "__main__":
    out = run_phase2_suite()
    print("\n=== PHASE 2 MODEL COMPARISON ===")
    for m in out["model_comparison"]:
        print(f"  {m['model']:<26} Acc={m['accuracy']:.4f} MacroF1={m['macro_f1']:.4f} Lat={m['latency_ms_mean']:.3f}ms Size={m['model_size_kb']:.1f}KB")
    print("\n=== PHASE 2 CLASS IMBALANCE (Bot / SSH-Patator / Web Attack) ===")
    for r in out["imbalance_comparison"]:
        print(f"  {r['strategy']:<32} MacroF1={r['macro_f1']:.4f} Focus={r['focus_f1']}")
    print(f"\n=== STRATIFIED {out['cv_summary']['n_splits']}-FOLD CV ===")
    print(f"  Acc={out['cv_summary']['accuracy_mean']:.4f} +/- {out['cv_summary']['accuracy_std']:.4f}, MacroF1={out['cv_summary']['macro_f1_mean']:.4f} +/- {out['cv_summary']['macro_f1_std']:.4f}")
    print(f"\n=== BRIER SCORE (Attack vs BENIGN) ===")
    print(f"  Baseline SVC={out['calibration']['brier_score_baseline_attack']}, CalibratedClassifierCV={out['calibration']['brier_score_calibrated_attack']}")
