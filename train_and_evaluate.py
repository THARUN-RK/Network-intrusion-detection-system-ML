"""
Network Intrusion Detection System (NIDS) - Leakage-Free Training & Real Evaluation Script

Trains the multiclass RBF SVC pipeline on the training split only, evaluates strictly on
the held-out test split, benchmarks single-row inference latency, persists the trained model
with joblib, and writes authentic evaluation metrics to metrics.json.
"""

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

import config
import preprocessing

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

METRICS_PATH = config.BASE_DIR / "metrics.json"


def _extract_serializable_hyperparameters(pipeline: Pipeline) -> Dict[str, Any]:
    """Read real hyperparameters directly from pipeline.get_params()."""
    params = pipeline.get_params()
    return {
        "algorithm": "SVC",
        "kernel": params.get("classifier__kernel"),
        "C": params.get("classifier__C"),
        "gamma": params.get("classifier__gamma"),
        "class_weight": params.get("classifier__class_weight"),
        "probability": params.get("classifier__probability"),
        "random_state": params.get("classifier__random_state"),
        "decision_function_shape": params.get("classifier__decision_function_shape"),
        "scaler": type(params.get("preprocessor__scaler")).__name__
        if params.get("preprocessor__scaler") is not None
        else "StandardScaler",
        "imputer_strategy": params.get("preprocessor__imputer__strategy"),
    }


def _measure_single_flow_latency(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    n_samples: int = 1000,
    warmup_runs: int = 3,
    random_state: int = 42,
) -> Dict[str, float]:
    """
    Time pipeline.predict on up to 1000 random test rows, 1 row at a time,
    after 3 warm-up runs. Returns mean and p95 latency in milliseconds.
    """
    rng = np.random.default_rng(random_state)
    total_rows = len(X_test)
    sample_count = min(n_samples, total_rows)
    if sample_count == 0:
        return {"mean": 0.0, "p95": 0.0}

    sample_indices = rng.choice(total_rows, size=sample_count, replace=False)

    # 3 warm-up runs
    for i in range(min(warmup_runs, total_rows)):
        _ = pipeline.predict(X_test.iloc[[i]])

    latencies_ms: List[float] = []
    for idx in sample_indices:
        row_df = X_test.iloc[[int(idx)]]
        t0 = time.perf_counter()
        _ = pipeline.predict(row_df)
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
    }


def _print_summary_table(metrics: Dict[str, Any]) -> None:
    """Print a clean human-readable evaluation summary table to stdout."""
    print("\n" + "=" * 78)
    print("NIDS MODEL EVALUATION SUMMARY (HELD-OUT TEST SET)")
    print("=" * 78)
    print(
        f"Dataset: {metrics['dataset']} | Features: {metrics['n_features']} | "
        f"Train: {metrics['n_train']} | Test: {metrics['n_test']}"
    )
    print(
        f"Accuracy: {metrics['accuracy'] * 100:.2f}% | "
        f"Error Rate: {metrics['error_rate'] * 100:.2f}% | "
        f"Macro F1: {metrics['macro']['f1'] * 100:.2f}% | "
        f"Macro Precision: {metrics['macro']['p'] * 100:.2f}%"
    )
    print(
        f"Inference Latency (1 row at a time): "
        f"mean={metrics['latency_ms']['mean']:.3f} ms, p95={metrics['latency_ms']['p95']:.3f} ms"
    )
    print("-" * 78)
    print(f"{'Class':<18} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Support':>10}")
    print("-" * 78)
    for row in metrics["per_class"]:
        flag = "  [low sample size]" if row["support"] < 30 else ""
        print(
            f"{row['name']:<18} {row['precision']:>10.4f} {row['recall']:>10.4f} "
            f"{row['f1']:>10.4f} {row['support']:>10d}{flag}"
        )
    print("=" * 78 + "\n")


def run_train_and_evaluate(
    metrics_output_path: Path = METRICS_PATH,
    model_output_path: Path = config.MODEL_PATH,
    metadata_output_path: Path = config.METADATA_PATH,
) -> Dict[str, Any]:
    """Execute full leakage-free training, held-out test evaluation, and artifact export."""
    logger.info("Loading and cleaning CIC-IDS2017 dataset...")
    raw_df = preprocessing.load_raw_dataset()
    X_raw, y_raw = preprocessing.preprocess_dataframe(raw_df)
    X_clean, y_clean, audit_stats = preprocessing.clean_features_and_labels(
        X_raw, y_raw, drop_inf_nan=True, drop_duplicates=True
    )
    logger.info(f"Cleaned dataset: {len(X_clean)} rows, {X_clean.shape[1]} features. Audit: {audit_stats}")

    # Stratified train/test split with random_state=42
    X_train_full, X_test, y_train_full, y_test, _ = preprocessing.stratified_clean_split(
        X_clean,
        y_clean,
        test_size=config.TEST_SPLIT_RATIO,
        random_state=42,
    )

    # Apply hardware RAM cap to training split only (if dataset exceeds cap)
    if len(X_train_full) > config.SVM_TRAIN_SAMPLE_SIZE:
        X_train, y_train = preprocessing.get_stratified_sample(
            X_train_full, y_train_full, max_samples=config.SVM_TRAIN_SAMPLE_SIZE, random_state=42
        )
    else:
        X_train, y_train = X_train_full, y_train_full

    n_features = int(X_train.shape[1])
    n_train = int(X_train.shape[0])
    n_test = int(X_test.shape[0])

    # Build Pipeline: Preprocessor (Sanitizer + Imputer + StandardScaler) + SVC(RBF)
    # Preserves exact model & hyperparameters (C=10, gamma=0.01, class_weight="balanced")
    prep_pipeline = preprocessing.build_feature_pipeline()
    svc = SVC(
        kernel="rbf",
        C=10,
        gamma=0.01,
        class_weight="balanced",
        probability=True,
        random_state=42,
    )
    pipeline = Pipeline([
        ("preprocessor", prep_pipeline),
        ("classifier", svc),
    ])

    logger.info(f"Fitting SVC(RBF) pipeline on {n_train} training rows ({n_features} features)...")
    t_train_start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    train_duration_sec = round(time.perf_counter() - t_train_start, 2)
    logger.info(f"Training finished in {train_duration_sec}s.")

    # Predict on held-out TEST set only
    logger.info(f"Evaluating strictly on {n_test} held-out test rows...")
    y_pred = pipeline.predict(X_test)
    classes = [str(c) for c in pipeline.classes_]

    accuracy = float(accuracy_score(y_test, y_pred))
    error_rate = float(1.0 - accuracy)

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )

    cls_report = classification_report(
        y_test, y_pred, labels=classes, output_dict=True, zero_division=0
    )
    per_class: List[Dict[str, Any]] = []
    for cls_name in classes:
        entry = cls_report.get(cls_name, {})
        per_class.append({
            "name": cls_name,
            "precision": float(entry.get("precision", 0.0)),
            "recall": float(entry.get("recall", 0.0)),
            "f1": float(entry.get("f1-score", 0.0)),
            "support": int(entry.get("support", 0)),
        })

    cm = confusion_matrix(y_test, y_pred, labels=classes).tolist()

    logger.info("Benchmarking single-row inference latency (1000 random test rows, 3 warm-up runs)...")
    latency_ms = _measure_single_flow_latency(pipeline, X_test, n_samples=1000, warmup_runs=3, random_state=42)

    hyperparameters = _extract_serializable_hyperparameters(pipeline)

    # Save trained model with joblib and keep model_metadata.json synchronized
    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_output_path, compress=3)
    logger.info(f"Saved trained model pipeline to {model_output_path}")

    metadata = {
        "model_type": "Support Vector Machine (SVC)",
        "kernel": hyperparameters["kernel"],
        "best_params": {
            "classifier__C": hyperparameters["C"],
            "classifier__gamma": hyperparameters["gamma"],
        },
        "training_duration_seconds": train_duration_sec,
        "feature_count": n_features,
        "feature_names": list(X_train.columns),
        "classes": classes,
        "training_samples_count": n_train,
    }
    metadata_output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metadata_output_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    metrics_payload: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "CIC-IDS2017",
        "label_mapping": dict(preprocessing.CANONICAL_LABEL_MAPPING),
        "n_features": n_features,
        "n_train": n_train,
        "n_test": n_test,
        "classes": classes,
        "hyperparameters": hyperparameters,
        "accuracy": accuracy,
        "error_rate": error_rate,
        "macro": {
            "p": float(macro_p),
            "r": float(macro_r),
            "f1": float(macro_f1),
        },
        "weighted": {
            "p": float(weighted_p),
            "r": float(weighted_r),
            "f1": float(weighted_f1),
        },
        "per_class": per_class,
        "confusion_matrix": cm,
        "latency_ms": latency_ms,
    }

    with open(metrics_output_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)
    logger.info(f"Saved real evaluation metrics to {metrics_output_path}")

    _print_summary_table(metrics_payload)
    return metrics_payload


if __name__ == "__main__":
    run_train_and_evaluate()
