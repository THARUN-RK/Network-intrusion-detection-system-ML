"""
Live Model Error Counter & Real-Time Evaluation Tracker

Maintains strict separation between:
1. Labelled test flows (where ground-truth actual_label is known) -> updates
   total_labelled, correct_predictions, incorrect_predictions, accuracy, error_percentage,
   timeline, and recent_errors.
2. Ordinary unlabelled live traffic (no ground truth) -> tracked separately under
   unlabelled_total and unlabelled_attacks_detected, NEVER counted as model errors.
"""

from collections import deque
from datetime import datetime, timezone
from threading import Lock
from typing import Any, Dict, Optional

import preprocessing


class LiveEvaluationTracker:
    """Thread-safe tracker for live labelled model evaluation vs. unlabelled traffic."""

    def __init__(self, max_timeline: int = 60, max_errors: int = 100):
        self._lock = Lock()
        self.total_labelled: int = 0
        self.correct_predictions: int = 0
        self.incorrect_predictions: int = 0
        self.timeline: deque = deque(maxlen=max_timeline)
        self.recent_errors: deque = deque(maxlen=max_errors)
        self.last_updated_at: Optional[str] = None

        # Separate counters for ordinary unlabelled live traffic
        self.unlabelled_total: int = 0
        self.unlabelled_attacks_detected: int = 0
        self.unlabelled_benign_detected: int = 0
        self._error_seq: int = 0

    def reset(self) -> None:
        """Resets counters (used in isolated unit tests)."""
        with self._lock:
            self.total_labelled = 0
            self.correct_predictions = 0
            self.incorrect_predictions = 0
            self.timeline.clear()
            self.recent_errors.clear()
            self.last_updated_at = None
            self.unlabelled_total = 0
            self.unlabelled_attacks_detected = 0
            self.unlabelled_benign_detected = 0
            self._error_seq = 0

    def record_labelled_flow(
        self,
        actual_label: str,
        predicted_label: str,
        confidence: float,
        source_ip: Optional[str] = None,
        destination_ip: Optional[str] = None,
        source: str = "simulator",
    ) -> Dict[str, Any]:
        """
        Records a labelled flow evaluation. Never fabricates errors: compares canonicalized
        actual_label against predicted_label directly.
        """
        actual = preprocessing.canonicalize_label(actual_label)
        predicted = str(predicted_label)
        now_iso = datetime.now(timezone.utc).isoformat()
        is_error = (actual != predicted)

        with self._lock:
            self.total_labelled += 1
            if is_error:
                self.incorrect_predictions += 1
            else:
                self.correct_predictions += 1

            acc = round((self.correct_predictions / self.total_labelled) * 100.0, 2)
            err_pct = round((self.incorrect_predictions / self.total_labelled) * 100.0, 2)
            self.last_updated_at = now_iso

            self.timeline.append({
                "timestamp": now_iso,
                "total_labelled": self.total_labelled,
                "correct_predictions": self.correct_predictions,
                "incorrect_predictions": self.incorrect_predictions,
                "accuracy_percent": acc,
                "error_percent": err_pct,
            })

            error_record = None
            if is_error:
                self._error_seq += 1
                error_record = {
                    "id": self._error_seq,
                    "timestamp": now_iso,
                    "source_ip": source_ip or "N/A",
                    "destination_ip": destination_ip or "N/A",
                    "actual_label": actual,
                    "predicted_label": predicted,
                    "confidence": round(float(confidence), 2),
                    "source": source,
                }
                self.recent_errors.appendleft(error_record)

            snapshot = self._build_snapshot_unlocked()

        return {
            "is_error": is_error,
            "error_record": error_record,
            "snapshot": snapshot,
        }

    def record_unlabelled_flow(self, predicted_label: str, status: str) -> Dict[str, Any]:
        """
        Records ordinary unlabelled live traffic separately.
        NEVER increments incorrect_predictions or modifies accuracy/error_percentage.
        """
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self.unlabelled_total += 1
            if str(status).upper() == "ATTACK" or str(predicted_label) != "BENIGN":
                self.unlabelled_attacks_detected += 1
            else:
                self.unlabelled_benign_detected += 1
            self.last_updated_at = now_iso
            return self._build_snapshot_unlocked()

    def _build_snapshot_unlocked(self) -> Dict[str, Any]:
        total = self.total_labelled
        acc = round((self.correct_predictions / total) * 100.0, 2) if total > 0 else None
        err_pct = round((self.incorrect_predictions / total) * 100.0, 2) if total > 0 else None
        return {
            "live_total": total,
            "live_correct": self.correct_predictions,
            "live_errors": self.incorrect_predictions,
            "live_accuracy_percent": acc,
            "live_error_percent": err_pct,
            "timeline": list(self.timeline),
            "recent_errors": list(self.recent_errors),
            "unlabelled_traffic": {
                "total": self.unlabelled_total,
                "attacks_detected": self.unlabelled_attacks_detected,
                "benign_detected": self.unlabelled_benign_detected,
            },
            "updated_at": self.last_updated_at,
        }

    def get_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return self._build_snapshot_unlocked()


live_eval_tracker = LiveEvaluationTracker()
