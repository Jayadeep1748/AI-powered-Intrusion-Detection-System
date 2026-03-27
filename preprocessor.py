"""
modules/preprocessor.py
Data cleaning and feature engineering pipeline for CSE-CIC-IDS2018.
Module 2 of the AI-IDS architecture.
"""

import numpy as np
import pandas as pd
import logging
from typing import List, Tuple, Optional, Dict

from config.settings import CIC_FEATURES, settings

logger = logging.getLogger(__name__)

# CIC-IDS2018 CSV column name → normalised internal name mapping
COLUMN_MAP: Dict[str, str] = {
    "Dst Port":           "dst_port",
    "Protocol":           "protocol",
    "Flow Duration":      "flow_duration",
    "Tot Fwd Pkts":       "tot_fwd_pkts",
    "Tot Bwd Pkts":       "tot_bwd_pkts",
    "TotLen Fwd Pkts":    "totlen_fwd_pkts",
    "TotLen Bwd Pkts":    "totlen_bwd_pkts",
    "Fwd Pkt Len Max":    "fwd_pkt_len_max",
    "Fwd Pkt Len Min":    "fwd_pkt_len_min",
    "Fwd Pkt Len Mean":   "fwd_pkt_len_mean",
    "Fwd Pkt Len Std":    "fwd_pkt_len_std",
    "Bwd Pkt Len Max":    "bwd_pkt_len_max",
    "Bwd Pkt Len Min":    "bwd_pkt_len_min",
    "Bwd Pkt Len Mean":   "bwd_pkt_len_mean",
    "Bwd Pkt Len Std":    "bwd_pkt_len_std",
    "Flow Byts/s":        "flow_byts_s",
    "Flow Pkts/s":        "flow_pkts_s",
    "Flow IAT Mean":      "flow_iat_mean",
    "Flow IAT Std":       "flow_iat_std",
    "Flow IAT Max":       "flow_iat_max",
    "Flow IAT Min":       "flow_iat_min",
    "Label":              "label",
}

# Infinite / extreme value clip threshold
INF_REPLACE = 1e9
CLIP_MAX    = 1e7


class CICPreprocessor:
    """
    Handles all data quality steps for CIC-IDS2018 CSVs:
      1. Column normalisation
      2. Infinite / NaN removal
      3. Duplicate removal
      4. Feature clipping
      5. Label encoding
      6. Train/val/test split
    """

    def __init__(self):
        self.feature_names = CIC_FEATURES
        self.label_col     = "Label"

    # ── Raw CSV loading ───────────────────────────────────────────────────────

    def load_csv(self, path: str) -> pd.DataFrame:
        """Load a single CIC-IDS2018 CSV file."""
        logger.info("Loading CSV: %s", path)
        df = pd.read_csv(
            path,
            encoding="utf-8",
            low_memory=False,
            on_bad_lines="skip",
        )
        df.columns = df.columns.str.strip()
        logger.info("Loaded %d rows, %d cols", len(df), len(df.columns))
        return df

    def load_all_csvs(self, csv_dir: str) -> pd.DataFrame:
        """Concatenate all 10-day CSV files from the dataset directory."""
        import glob
        files = sorted(glob.glob(f"{csv_dir}/*.csv"))
        if not files:
            raise FileNotFoundError(f"No CSVs found in {csv_dir}")
        frames = [self.load_csv(f) for f in files]
        df = pd.concat(frames, ignore_index=True)
        logger.info("Combined dataset: %d rows", len(df))
        return df

    # ── Cleaning ─────────────────────────────────────────────────────────────

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        original = len(df)

        # 1. Strip column names
        df.columns = df.columns.str.strip()

        # 2. Replace inf / -inf
        df.replace([np.inf, -np.inf], np.nan, inplace=True)

        # 3. Drop rows where >20% of features are NaN
        threshold = int(len(self.feature_names) * 0.8)
        df.dropna(thresh=threshold, inplace=True)

        # 4. Fill remaining NaN with column median
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

        # 5. Drop duplicates
        df.drop_duplicates(inplace=True)

        # 6. Clip extreme values
        for col in self.feature_names:
            if col in df.columns:
                df[col] = df[col].clip(lower=-CLIP_MAX, upper=CLIP_MAX)

        dropped = original - len(df)
        logger.info("Cleaning removed %d rows (%.2f%%)", dropped, dropped / original * 100)
        return df.reset_index(drop=True)

    # ── Feature extraction ────────────────────────────────────────────────────

    def extract_features(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Returns X (features), y (string labels), feature_names.
        Fills missing feature columns with 0.
        """
        for col in self.feature_names:
            if col not in df.columns:
                logger.warning("Feature '%s' missing — filling with 0", col)
                df[col] = 0.0

        X = df[self.feature_names].values.astype(np.float32)
        y = df[self.label_col].astype(str).str.strip().values if self.label_col in df.columns else np.array(["Unknown"] * len(df))
        return X, y, self.feature_names

    # ── Class label normalisation ─────────────────────────────────────────────

    @staticmethod
    def normalise_labels(y: np.ndarray) -> np.ndarray:
        """
        Normalise inconsistent label strings found across CIC-IDS2018 CSV files.
        """
        mapping = {
            "BENIGN": "Benign",
            "Benign": "Benign",
            "FTP-BruteForce":           "FTP-BruteForce",
            "SSH-Bruteforce":           "SSH-Bruteforce",
            "DoS attacks-GoldenEye":    "DoS attacks-GoldenEye",
            "DoS attacks-Hulk":         "DoS attacks-Hulk",
            "DoS attacks-Slowhttptest": "DoS attacks-Slowhttptest",
            "DoS attacks-SlowLoris":    "DoS attacks-SlowLoris",
            "DDoS attack-LOIC-HTTP":    "DDoS attack-LOIC-HTTP",
            "DDoS attack-HOIC":         "DDoS attack-HOIC",
            "Infilteration":            "Infiltration",
            "Infiltration":             "Infiltration",
            "Bot":                      "Bot",
            "Brute Force -Web":         "Brute Force-Web",
            "Brute Force -XSS":         "Brute Force-XSS",
            "SQL Injection":            "SQL Injection",
        }
        return np.array([mapping.get(lbl, lbl) for lbl in y])

    # ── Train/Val/Test split ──────────────────────────────────────────────────

    def split(
        self,
        X: np.ndarray,
        y: np.ndarray,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        random_state: int = 42,
    ) -> Tuple:
        from sklearn.model_selection import train_test_split
        X_train, X_tmp, y_train, y_tmp = train_test_split(
            X, y, test_size=val_ratio + test_ratio, random_state=random_state, stratify=y
        )
        split_ratio = test_ratio / (val_ratio + test_ratio)
        X_val, X_test, y_val, y_test = train_test_split(
            X_tmp, y_tmp, test_size=split_ratio, random_state=random_state, stratify=y_tmp
        )
        logger.info("Split — train: %d | val: %d | test: %d", len(X_train), len(X_val), len(X_test))
        return X_train, X_val, X_test, y_train, y_val, y_test

    # ── SMOTE oversampling for class imbalance ────────────────────────────────

    def apply_smote(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply SMOTE to minority attack classes.
        CIC-IDS2018 is highly imbalanced (Benign >> attacks).
        """
        try:
            from imblearn.over_sampling import SMOTE
            sm = SMOTE(random_state=42, k_neighbors=5)
            X_res, y_res = sm.fit_resample(X, y)
            logger.info("SMOTE: %d → %d samples", len(X), len(X_res))
            return X_res, y_res
        except ImportError:
            logger.warning("imbalanced-learn not installed — skipping SMOTE")
            return X, y

    # ── Single flow dict → feature vector ────────────────────────────────────

    def flow_dict_to_vector(self, flow_dict: dict) -> List[float]:
        """
        Convert a FlowFeatures pydantic model (as dict) into
        an ordered 80-element list matching self.feature_names.
        """
        from config.settings import CIC_FEATURES
        snake_to_title = {
            f.lower().replace(" ", "_").replace("/", "_").replace("-", "_"): f
            for f in CIC_FEATURES
        }
        vec = []
        for feat in CIC_FEATURES:
            key = feat.lower().replace(" ", "_").replace("/", "_").replace("-", "_")
            vec.append(float(flow_dict.get(key, flow_dict.get(feat, 0.0))))
        return vec


preprocessor = CICPreprocessor()
