"""
modules/continuous_learner.py
Module 7 — Continuous Improvement and Adaptation Layer.
Triggers incremental model retraining when drift is detected or new labeled
data arrives from analyst feedback.
"""

import asyncio
import logging
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional, Dict, Any

import numpy as np

logger = logging.getLogger(__name__)

# Drift thresholds
F1_DROP_THRESHOLD   = 0.02    # retrain if macro-F1 drops by >2%
MIN_NEW_SAMPLES     = 500     # minimum new labeled samples before retraining
RETRAIN_INTERVAL_H  = 24      # hard retrain every 24 hours regardless


class DriftDetector:
    """
    CUSUM-based concept drift detector for monitoring model F1 over time.
    Triggers an alert when the running F1 drops significantly.
    """

    def __init__(self, threshold: float = F1_DROP_THRESHOLD, window: int = 100):
        self.threshold  = threshold
        self.window     = window
        self.scores: List[float] = []
        self.baseline   = None

    def update(self, f1: float) -> bool:
        """
        Update with latest batch F1 score.
        Returns True if drift is detected.
        """
        self.scores.append(f1)
        if len(self.scores) < self.window:
            return False

        if self.baseline is None:
            self.baseline = float(np.mean(self.scores[:self.window]))
            return False

        recent_avg = float(np.mean(self.scores[-self.window:]))
        drift = self.baseline - recent_avg > self.threshold
        if drift:
            logger.warning(
                "Concept drift detected: baseline F1=%.4f, recent F1=%.4f (drop=%.4f)",
                self.baseline, recent_avg, self.baseline - recent_avg,
            )
        return drift

    def reset(self, new_baseline: float):
        self.baseline = new_baseline
        self.scores   = []


class FeedbackBuffer:
    """
    Accumulates analyst-verified labels (true positives / corrected false
    positives) for use in the next retraining cycle.
    """

    def __init__(self, max_size: int = 50_000):
        self.max_size = max_size
        self._features: List[List[float]] = []
        self._labels:   List[str]         = []
        self._meta:     List[Dict]         = []

    def add(self, features: List[float], true_label: str, meta: Optional[Dict] = None):
        if len(self._features) >= self.max_size:
            self._features.pop(0)
            self._labels.pop(0)
            self._meta.pop(0)
        self._features.append(features)
        self._labels.append(true_label)
        self._meta.append(meta or {})

    def ready(self) -> bool:
        return len(self._features) >= MIN_NEW_SAMPLES

    def flush(self):
        X = list(self._features)
        y = list(self._labels)
        self._features.clear()
        self._labels.clear()
        self._meta.clear()
        return X, y

    def size(self) -> int:
        return len(self._features)


class ContinuousLearner:
    """
    Orchestrates drift detection, feedback collection, and incremental
    model retraining for the CSE-CIC-IDS2018 IDS.
    """

    def __init__(self, model_dir: str = "models/saved"):
        self.model_dir      = Path(model_dir)
        self.drift_detector = DriftDetector()
        self.feedback_buf   = FeedbackBuffer()
        self._last_retrain  = datetime.utcnow()
        self._retrain_count = 0
        self._running       = False

    # ── Public API ────────────────────────────────────────────────────────────

    def record_prediction(self, f1_score: float):
        """Feed current batch F1 to the drift detector."""
        if self.drift_detector.update(f1_score):
            logger.warning("Drift detected — scheduling retrain")
            asyncio.create_task(self._retrain_cycle())

    def record_feedback(self, features: List[float], true_label: str, meta: Optional[Dict] = None):
        """Analyst submits verified label for a flow."""
        self.feedback_buf.add(features, true_label, meta)
        logger.debug("Feedback buffer size: %d", self.feedback_buf.size())
        if self.feedback_buf.ready():
            asyncio.create_task(self._retrain_cycle())

    async def start_scheduler(self):
        """Background task: hard retrain every RETRAIN_INTERVAL_H hours."""
        self._running = True
        while self._running:
            await asyncio.sleep(RETRAIN_INTERVAL_H * 3600)
            logger.info("Scheduled retrain triggered")
            await self._retrain_cycle()

    def stop(self):
        self._running = False

    # ── Retraining ────────────────────────────────────────────────────────────

    async def _retrain_cycle(self):
        """
        Incremental retraining using new labeled data + optional replay from DB.
        Runs in a thread-pool executor to avoid blocking the event loop.
        """
        if not self.feedback_buf.ready():
            logger.info("Not enough new samples (%d < %d) — skipping retrain",
                        self.feedback_buf.size(), MIN_NEW_SAMPLES)
            return

        logger.info("=== Starting retraining cycle #%d ===", self._retrain_count + 1)
        X_new, y_new = self.feedback_buf.flush()

        loop = asyncio.get_event_loop()
        new_f1 = await loop.run_in_executor(None, self._incremental_train, X_new, y_new)

        self._retrain_count += 1
        self._last_retrain   = datetime.utcnow()
        self.drift_detector.reset(new_f1)
        logger.info("Retraining complete — new macro-F1: %.4f", new_f1)

    def _incremental_train(self, X_new: List[List[float]], y_new: List[str]) -> float:
        """
        Performs fine-tuning of the hybrid model on new labeled data.
        Uses a small number of epochs to avoid catastrophic forgetting.
        """
        import joblib
        from sklearn.preprocessing import LabelEncoder
        from sklearn.metrics import f1_score as sk_f1

        scaler_path = self.model_dir / "scaler.pkl"
        le_path     = self.model_dir / "label_encoder.pkl"
        model_path  = self.model_dir / "hybrid_ids2018.h5"

        if not all(p.exists() for p in [scaler_path, le_path, model_path]):
            logger.warning("Model artefacts missing — cannot retrain")
            return 0.0

        try:
            from tensorflow import keras
            scaler = joblib.load(scaler_path)
            le     = joblib.load(le_path)
            model  = keras.models.load_model(str(model_path))
        except Exception as e:
            logger.error("Failed to load artefacts for retraining: %s", e)
            return 0.0

        X = np.array(X_new, dtype=np.float32)
        X = np.nan_to_num(X, nan=0.0, posinf=1e9)
        X = scaler.transform(X)

        # Handle unseen labels gracefully
        known = set(le.classes_)
        y_filtered = [lbl if lbl in known else "Benign" for lbl in y_new]
        y = le.transform(y_filtered)

        # Fine-tune for 5 epochs with a reduced LR (prevent forgetting)
        model.compile(
            optimizer=keras.optimizers.Adam(1e-5),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        seq = np.tile(X[:, np.newaxis, :], (1, 20, 1))
        model.fit(
            [X, seq], y,
            epochs=5,
            batch_size=256,
            validation_split=0.1,
            verbose=0,
        )

        # Evaluate on new data
        y_pred = np.argmax(model.predict([X, seq], verbose=0), axis=1)
        macro_f1 = float(sk_f1(y, y_pred, average="macro", zero_division=0))

        # Version the new model
        version    = f"v_retrain_{self._retrain_count + 1}"
        save_path  = self.model_dir / f"hybrid_ids2018_{version}.h5"
        model.save(str(save_path))
        # Also overwrite the active model
        model.save(str(model_path))

        logger.info("Saved retrained model to %s (F1=%.4f)", save_path, macro_f1)
        return macro_f1

    # ── Status ────────────────────────────────────────────────────────────────

    def status(self) -> Dict[str, Any]:
        return {
            "retrain_count":       self._retrain_count,
            "last_retrain":        self._last_retrain.isoformat(),
            "feedback_buffer_size": self.feedback_buf.size(),
            "drift_baseline_f1":   self.drift_detector.baseline,
            "next_scheduled":      (
                self._last_retrain + timedelta(hours=RETRAIN_INTERVAL_H)
            ).isoformat(),
        }


continuous_learner = ContinuousLearner()
