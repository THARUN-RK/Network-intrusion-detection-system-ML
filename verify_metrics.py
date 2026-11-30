"""
Verification script for metrics.json mathematical consistency.
Recomputes macro F1 (and macro precision/recall, error rate, and confusion matrix totals)
from per_class entries in metrics.json and asserts exact agreement within 1e-6.
"""

import json
import sys
from pathlib import Path

METRICS_PATH = Path(__file__).resolve().parent / "metrics.json"


def verify_metrics(metrics_path: Path = METRICS_PATH) -> None:
    if not metrics_path.exists():
        raise FileNotFoundError(f"metrics.json not found at {metrics_path}")

    with open(metrics_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    per_class = data["per_class"]
    assert len(per_class) > 0, "per_class must not be empty"

    recomputed_macro_f1 = sum(item["f1"] for item in per_class) / len(per_class)
    recomputed_macro_p = sum(item["precision"] for item in per_class) / len(per_class)
    recomputed_macro_r = sum(item["recall"] for item in per_class) / len(per_class)

    reported_macro_f1 = data["macro"]["f1"]
    reported_macro_p = data["macro"]["p"]
    reported_macro_r = data["macro"]["r"]

    diff_f1 = abs(recomputed_macro_f1 - reported_macro_f1)
    assert diff_f1 <= 1e-6, (
        f"Macro F1 mismatch: recomputed={recomputed_macro_f1:.8f}, "
        f"reported={reported_macro_f1:.8f}, diff={diff_f1:.8e}"
    )
    assert abs(recomputed_macro_p - reported_macro_p) <= 1e-6, "Macro precision mismatch"
    assert abs(recomputed_macro_r - reported_macro_r) <= 1e-6, "Macro recall mismatch"
    assert abs(data["error_rate"] - (1.0 - data["accuracy"])) <= 1e-6, "Error rate mismatch"

    total_support = sum(item["support"] for item in per_class)
    assert total_support == data["n_test"], f"Support sum {total_support} != n_test {data['n_test']}"

    cm = data["confusion_matrix"]
    n_classes = len(data["classes"])
    assert len(cm) == n_classes and all(len(row) == n_classes for row in cm), "Confusion matrix shape mismatch"
    assert sum(sum(row) for row in cm) == data["n_test"], "Confusion matrix sum != n_test"

    print(
        f"PASS: metrics.json verified | n_test={data['n_test']} | "
        f"recomputed_macro_f1={recomputed_macro_f1:.8f} == macro.f1={reported_macro_f1:.8f} "
        f"(diff={diff_f1:.2e})"
    )


if __name__ == "__main__":
    try:
        verify_metrics()
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        sys.exit(1)
