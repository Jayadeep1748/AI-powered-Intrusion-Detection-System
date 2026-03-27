"""
modules/model_engine.py
Loads CNN / BiLSTM / Hybrid models trained on CSE-CIC-IDS2018
and exposes a unified predict() interface.
"""

import numpy as np
import joblib
import time
import logging
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

logger = logging.getLogger(__name__)


class ModelEngine:
    """
    Loads pre-trained deep learning models for CIC-IDS2018 classification.

    Models expected at:
      models/saved/cnn_ids2018.h5
      models/saved/bilstm_ids2018.h5
      models/saved/hybrid_ids2018.h5
      models/saved/scaler.pkl          (StandardScaler fitted on training set)
      models/saved/label_encoder.pkl   (LabelEncoder for 15 classes)

    Replace the _load_*() stubs with your actual Keras/PyTorch loading code.
    """

    NUM_FEATURES = 80
    NUM_CLASSES  = 15
    SEQUENCE_LEN = 20      # time-steps window for LSTM

    def __init__(self, model_dir: str = "models/saved"):
        self.model_dir = Path(model_dir)
        self.cnn    = None
        self.lstm   = None
        self.hybrid = None
        self.scaler        = None
        self.label_encoder = None
        self._loaded = False

    # ── Loading ──────────────────────────────────────────────────────────────

    def load(self):
        """Load all artefacts. Called once at startup."""
        logger.info("Loading IDS models from %s", self.model_dir)
        try:
            self.scaler        = self._load_scaler()
            self.label_encoder = self._load_label_encoder()
            self.cnn    = self._load_cnn()
            self.lstm   = self._load_lstm()
            self.hybrid = self._load_hybrid()
            self._loaded = True
            logger.info("All models loaded successfully")
        except Exception as e:
            logger.error("Model loading failed: %s — running in mock mode", e)
            self._loaded = False

    def _load_scaler(self):
        path = self.model_dir / "scaler.pkl"
        if path.exists():
            return joblib.load(path)
        logger.warning("Scaler not found at %s — using identity transform", path)
        return None

    def _load_label_encoder(self):
        path = self.model_dir / "label_encoder.pkl"
        if path.exists():
            return joblib.load(path)
        return None

    def _load_cnn(self):
        """Load Keras CNN model."""
        path = self.model_dir / "cnn_ids2018.h5"
        if path.exists():
            from tensorflow import keras
            return keras.models.load_model(str(path))
        return None

    def _load_lstm(self):
        """Load Keras BiLSTM model."""
        path = self.model_dir / "bilstm_ids2018.h5"
        if path.exists():
            from tensorflow import keras
            return keras.models.load_model(str(path))
        return None

    def _load_hybrid(self):
        """Load Keras Hybrid (CNN + BiLSTM) model."""
        path = self.model_dir / "hybrid_ids2018.h5"
        if path.exists():
            from tensorflow import keras
            return keras.models.load_model(str(path))
        return None

    # ── Preprocessing ─────────────────────────────────────────────────────────

    def preprocess(self, raw_features: List[float]) -> np.ndarray:
        """
        Normalise a single 80-feature vector.
        Replaces inf/nan, then applies the fitted StandardScaler.
        """
        x = np.array(raw_features, dtype=np.float32).reshape(1, -1)
        x = np.nan_to_num(x, nan=0.0, posinf=1e9, neginf=-1e9)
        if self.scaler is not None:
            x = self.scaler.transform(x)
        return x

    def preprocess_batch(self, batch: List[List[float]]) -> np.ndarray:
        x = np.array(batch, dtype=np.float32)
        x = np.nan_to_num(x, nan=0.0, posinf=1e9, neginf=-1e9)
        if self.scaler is not None:
            x = self.scaler.transform(x)
        return x

    def to_sequence(self, x: np.ndarray) -> np.ndarray:
        """Pad/tile a feature matrix into (1, SEQUENCE_LEN, NUM_FEATURES)."""
        if x.shape[0] < self.SEQUENCE_LEN:
            pad = np.zeros((self.SEQUENCE_LEN - x.shape[0], self.NUM_FEATURES))
            x = np.vstack([pad, x])
        return x[-self.SEQUENCE_LEN:].reshape(1, self.SEQUENCE_LEN, self.NUM_FEATURES)

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict_single(
        self,
        raw_features: List[float],
        model: str = "hybrid",
    ) -> Dict[str, Any]:
        """
        Run inference on one 80-feature vector.

        Returns:
            {
              predicted_label: str,
              confidence: float,
              anomaly_score: float,
              class_probabilities: {label: prob},
              latency_ms: float,
            }
        """
        t0 = time.perf_counter()
        x = self.preprocess(raw_features)

        if not self._loaded:
            return self._mock_prediction(raw_features, t0)

        m = {"cnn": self.cnn, "bilstm": self.lstm, "hybrid": self.hybrid}.get(model, self.hybrid)

        if model == "bilstm":
            inp = self.to_sequence(x)
            probs = m.predict(inp, verbose=0)[0]
        else:
            probs = m.predict(x, verbose=0)[0]

        class_idx  = int(np.argmax(probs))
        confidence = float(probs[class_idx])

        if self.label_encoder:
            label = self.label_encoder.inverse_transform([class_idx])[0]
            all_labels = self.label_encoder.classes_
        else:
            from config.settings import ATTACK_LABELS
            label     = ATTACK_LABELS.get(class_idx, "Unknown")
            all_labels = list(ATTACK_LABELS.values())

        # Anomaly score: 1 - P(Benign)
        benign_idx   = list(all_labels).index("Benign") if "Benign" in all_labels else 0
        anomaly_score = float(1.0 - probs[benign_idx])

        latency_ms = (time.perf_counter() - t0) * 1000

        return {
            "predicted_label":    label,
            "confidence":         round(confidence, 4),
            "anomaly_score":      round(anomaly_score, 4),
            "class_probabilities": {str(all_labels[i]): round(float(p), 4) for i, p in enumerate(probs)},
            "latency_ms":         round(latency_ms, 2),
        }

    def predict_batch(
        self,
        raw_batch: List[List[float]],
        model: str = "hybrid",
    ) -> Tuple[List[Dict], float]:
        """Batch inference. Returns (list_of_predictions, total_latency_ms)."""
        t0 = time.perf_counter()
        x  = self.preprocess_batch(raw_batch)

        if not self._loaded:
            results = [self._mock_prediction(f, t0) for f in raw_batch]
            return results, (time.perf_counter() - t0) * 1000

        m = {"cnn": self.cnn, "bilstm": self.lstm, "hybrid": self.hybrid}.get(model, self.hybrid)
        probs_batch = m.predict(x, verbose=0)

        from config.settings import ATTACK_LABELS
        results = []
        for probs in probs_batch:
            idx  = int(np.argmax(probs))
            label = ATTACK_LABELS.get(idx, "Unknown")
            benign_idx = 0
            results.append({
                "predicted_label": label,
                "confidence":      round(float(probs[idx]), 4),
                "anomaly_score":   round(float(1.0 - probs[benign_idx]), 4),
            })

        return results, round((time.perf_counter() - t0) * 1000, 2)

    # ── Mock (no models loaded) ───────────────────────────────────────────────

    def _mock_prediction(self, raw_features: List[float], t0: float) -> Dict[str, Any]:
        """
        Deterministic mock based on flow_duration heuristic.
        Replace with real model output in production.
        """
        import random
        from config.settings import ATTACK_LABELS
        rng    = random.Random(int(sum(raw_features[:5])) % 10000)
        is_atk = rng.random() > 0.85
        if is_atk:
            label = ATTACK_LABELS[rng.randint(1, 13)]
            conf  = round(rng.uniform(0.72, 0.99), 4)
        else:
            label = "Benign"
            conf  = round(rng.uniform(0.88, 0.999), 4)
        return {
            "predicted_label":    label,
            "confidence":         conf,
            "anomaly_score":      round(1.0 - conf if label == "Benign" else rng.uniform(0.55, 0.98), 4),
            "class_probabilities": {},
            "latency_ms":         round((time.perf_counter() - t0) * 1000, 2),
        }


# Singleton
model_engine = ModelEngine()
