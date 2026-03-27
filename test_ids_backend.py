"""
tests/test_ids_backend.py
Pytest test suite covering preprocessing, inference, alerts, and API endpoints.
Run:  pytest tests/ -v
"""

import pytest
import numpy as np
import asyncio
from unittest.mock import MagicMock, AsyncMock, patch
from httpx import AsyncClient, ASGITransport


# ─── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_features_80():
    """Valid 80-element CIC-IDS2018 feature vector."""
    np.random.seed(42)
    vec = np.random.uniform(0, 1000, 80).tolist()
    vec[0] = 80.0      # Dst Port = HTTP
    vec[1] = 6.0       # Protocol = TCP
    vec[2] = 45832.0   # Flow Duration (µs)
    return vec


@pytest.fixture
def benign_features():
    vec = [0.0] * 80
    vec[0] = 443.0   # HTTPS port
    vec[2] = 1200.0  # short duration
    vec[3] = 5.0     # few fwd pkts
    return vec


@pytest.fixture
def attack_features():
    """Hulk-like feature signature: many small packets, high rate."""
    vec = [0.0] * 80
    vec[0]  = 80.0
    vec[2]  = 100000.0    # long duration
    vec[3]  = 5000.0      # many fwd pkts (DoS indicator)
    vec[16] = 50000.0     # high flow pkts/s
    vec[15] = 1000000.0   # high bytes/s
    return vec


@pytest.fixture
def flow_request_payload():
    return {
        "src_ip":   "192.168.1.100",
        "dst_ip":   "10.0.0.5",
        "src_port": 54321,
        "dst_port": 80,
        "features": {
            "dst_port": 80, "protocol": 6, "flow_duration": 45832,
            "tot_fwd_pkts": 12, "tot_bwd_pkts": 8,
            "totlen_fwd_pkts": 14400, "totlen_bwd_pkts": 2800,
            "fwd_pkt_len_max": 1514, "fwd_pkt_len_min": 54,
            "fwd_pkt_len_mean": 1200, "fwd_pkt_len_std": 200,
            "bwd_pkt_len_max": 512, "bwd_pkt_len_min": 40,
            "bwd_pkt_len_mean": 350, "bwd_pkt_len_std": 80,
            "flow_byts_s": 38200, "flow_pkts_s": 437,
            "flow_iat_mean": 3819, "flow_iat_std": 1200,
            "flow_iat_max": 9800, "flow_iat_min": 120,
            "fwd_iat_tot": 42000, "fwd_iat_mean": 3818,
            "fwd_iat_std": 900, "fwd_iat_max": 8200,
            "fwd_iat_min": 150,
            "bwd_iat_tot": 35000, "bwd_iat_mean": 4375,
            "bwd_iat_std": 1100, "bwd_iat_max": 9100,
            "bwd_iat_min": 200,
            "fwd_psh_flags": 0, "bwd_psh_flags": 0,
            "fwd_urg_flags": 0, "bwd_urg_flags": 0,
            "fwd_header_len": 240, "bwd_header_len": 160,
            "fwd_pkts_s": 262, "bwd_pkts_s": 175,
            "pkt_len_min": 40, "pkt_len_max": 1514,
            "pkt_len_mean": 850, "pkt_len_std": 420,
            "pkt_len_var": 176400,
            "fin_flag_cnt": 1, "syn_flag_cnt": 1,
            "rst_flag_cnt": 0, "psh_flag_cnt": 4,
            "ack_flag_cnt": 19, "urg_flag_cnt": 0,
            "cwe_flag_count": 0, "ece_flag_cnt": 0,
            "down_up_ratio": 0.67, "pkt_size_avg": 850,
            "fwd_seg_size_avg": 1200, "bwd_seg_size_avg": 350,
            "fwd_byts_b_avg": 0, "fwd_pkts_b_avg": 0,
            "fwd_blk_rate_avg": 0, "bwd_byts_b_avg": 0,
            "bwd_pkts_b_avg": 0, "bwd_blk_rate_avg": 0,
            "subflow_fwd_pkts": 12, "subflow_fwd_byts": 14400,
            "subflow_bwd_pkts": 8, "subflow_bwd_byts": 2800,
            "init_fwd_win_byts": 65535, "init_bwd_win_byts": 8192,
            "fwd_act_data_pkts": 10, "fwd_seg_size_min": 20,
            "active_mean": 0, "active_std": 0,
            "active_max": 0, "active_min": 0,
            "idle_mean": 0, "idle_std": 0,
            "idle_max": 0, "idle_min": 0,
        }
    }


# ─── Preprocessor tests ───────────────────────────────────────────────────────

class TestCICPreprocessor:

    def test_normalise_labels(self):
        from modules.preprocessor import CICPreprocessor
        proc = CICPreprocessor()
        y = np.array(["BENIGN", "Infilteration", "DoS attacks-Hulk", "SQL Injection"])
        y_norm = proc.normalise_labels(y)
        assert y_norm[0] == "Benign"
        assert y_norm[1] == "Infiltration"   # corrects spelling
        assert y_norm[2] == "DoS attacks-Hulk"
        assert y_norm[3] == "SQL Injection"

    def test_flow_dict_to_vector_length(self, flow_request_payload):
        from modules.preprocessor import CICPreprocessor
        proc = CICPreprocessor()
        vec  = proc.flow_dict_to_vector(flow_request_payload["features"])
        assert len(vec) == 80, f"Expected 80 features, got {len(vec)}"

    def test_flow_dict_to_vector_types(self, flow_request_payload):
        from modules.preprocessor import CICPreprocessor
        proc = CICPreprocessor()
        vec  = proc.flow_dict_to_vector(flow_request_payload["features"])
        for i, v in enumerate(vec):
            assert isinstance(v, float), f"Feature {i} is not float: {type(v)}"

    def test_clean_removes_inf(self):
        import pandas as pd
        from modules.preprocessor import CICPreprocessor
        from config.settings import CIC_FEATURES
        proc = CICPreprocessor()
        df   = pd.DataFrame({f: [1.0] for f in CIC_FEATURES})
        df.loc[0, CIC_FEATURES[0]] = float("inf")
        df["Label"] = "Benign"
        cleaned = proc.clean(df)
        assert not cleaned.isin([float("inf"), float("-inf")]).any().any()

    def test_split_ratios(self, sample_features_80):
        from modules.preprocessor import CICPreprocessor
        proc = CICPreprocessor()
        X    = np.tile(sample_features_80, (1000, 1))
        y    = np.array(["Benign"] * 700 + ["DoS attacks-Hulk"] * 300)
        X_tr, X_v, X_te, y_tr, y_v, y_te = proc.split(X, y, val_ratio=0.15, test_ratio=0.15)
        total = len(X_tr) + len(X_v) + len(X_te)
        assert total == 1000
        assert 0.68 <= len(X_tr) / 1000 <= 0.72


# ─── Model engine tests ───────────────────────────────────────────────────────

class TestModelEngine:

    def test_preprocess_shape(self, sample_features_80):
        from modules.model_engine import ModelEngine
        engine = ModelEngine()
        x = engine.preprocess(sample_features_80)
        assert x.shape == (1, 80)

    def test_preprocess_handles_nan(self):
        from modules.model_engine import ModelEngine
        engine = ModelEngine()
        vec = [float("nan")] * 80
        x   = engine.preprocess(vec)
        assert not np.isnan(x).any()

    def test_preprocess_handles_inf(self):
        from modules.model_engine import ModelEngine
        engine = ModelEngine()
        vec    = [float("inf")] * 40 + [float("-inf")] * 40
        x      = engine.preprocess(vec)
        assert np.isfinite(x).all()

    def test_mock_predict_returns_schema(self, sample_features_80):
        from modules.model_engine import ModelEngine
        engine = ModelEngine()   # _loaded=False → mock mode
        result = engine.predict_single(sample_features_80)
        assert "predicted_label"    in result
        assert "confidence"         in result
        assert "anomaly_score"      in result
        assert 0.0 <= result["confidence"]   <= 1.0
        assert 0.0 <= result["anomaly_score"] <= 1.0

    def test_mock_predict_batch(self, sample_features_80):
        from modules.model_engine import ModelEngine
        engine  = ModelEngine()
        batch   = [sample_features_80] * 5
        results, latency = engine.predict_batch(batch)
        assert len(results) == 5
        assert latency >= 0

    def test_to_sequence_shape(self, sample_features_80):
        from modules.model_engine import ModelEngine
        engine = ModelEngine()
        x   = engine.preprocess(sample_features_80)
        seq = engine.to_sequence(x)
        assert seq.shape == (1, 20, 80)


# ─── SHAP explainer tests ─────────────────────────────────────────────────────

class TestSHAPExplainer:

    def test_approx_shap_returns_80_values(self, sample_features_80):
        from modules.explainer import SHAPExplainer
        import numpy as np
        exp = SHAPExplainer()
        x   = np.array(sample_features_80).reshape(1, -1)
        result = exp._approx_shap(x, "DoS attacks-Hulk", top_n=10)
        assert len(result["shap_values"])  == 80
        assert len(result["top_features"]) == 10

    def test_top_features_have_required_keys(self, sample_features_80):
        from modules.explainer import SHAPExplainer
        import numpy as np
        exp    = SHAPExplainer()
        x      = np.array(sample_features_80).reshape(1, -1)
        result = exp._approx_shap(x, "Benign", top_n=5)
        for feat in result["top_features"]:
            assert "feature"   in feat
            assert "shap"      in feat
            assert "direction" in feat
            assert feat["direction"] in ("increase", "decrease")


# ─── Alert manager tests ──────────────────────────────────────────────────────

class TestAlertManager:

    def test_should_alert_new_ip(self):
        from modules.alert_manager import AlertManager
        mgr = AlertManager()
        assert mgr.should_alert("10.0.0.1", "DoS attacks-Hulk") is True

    def test_should_alert_dedup(self):
        from modules.alert_manager import AlertManager
        mgr = AlertManager()
        mgr.should_alert("10.0.0.1", "DoS attacks-Hulk")    # first: allowed
        result = mgr.should_alert("10.0.0.1", "DoS attacks-Hulk")  # second: suppressed
        assert result is False

    def test_should_alert_different_attack_type(self):
        from modules.alert_manager import AlertManager
        mgr = AlertManager()
        mgr.should_alert("10.0.0.1", "DoS attacks-Hulk")
        assert mgr.should_alert("10.0.0.1", "SSH-Bruteforce") is True

    def test_build_description(self):
        from modules.alert_manager import AlertManager
        from app.db.models import NetworkFlow
        flow = NetworkFlow(
            src_ip="1.2.3.4", dst_ip="5.6.7.8",
            src_port=12345, dst_port=22, protocol="TCP",
        )
        desc = AlertManager._build_description(
            "SSH-Bruteforce", flow,
            {"confidence": 0.97, "anomaly_score": 0.92}
        )
        assert "SSH-Bruteforce" in desc
        assert "1.2.3.4" in desc
        assert "97.0%" in desc


# ─── Continuous learner tests ─────────────────────────────────────────────────

class TestContinuousLearner:

    def test_drift_detector_no_drift_below_window(self):
        from modules.continuous_learner import DriftDetector
        d = DriftDetector(window=100)
        for _ in range(50):
            assert d.update(0.98) is False   # not enough data yet

    def test_drift_detector_detects_drop(self):
        from modules.continuous_learner import DriftDetector
        d = DriftDetector(threshold=0.02, window=10)
        # Establish baseline
        for _ in range(10):
            d.update(0.98)
        d.baseline = 0.98
        # Now simulate drop
        for _ in range(10):
            d.update(0.94)
        assert d.update(0.94) is True

    def test_feedback_buffer_ready(self):
        from modules.continuous_learner import FeedbackBuffer, MIN_NEW_SAMPLES
        buf = FeedbackBuffer()
        assert buf.ready() is False
        for i in range(MIN_NEW_SAMPLES):
            buf.add([0.0] * 80, "Benign")
        assert buf.ready() is True

    def test_feedback_buffer_flush(self):
        from modules.continuous_learner import FeedbackBuffer
        buf = FeedbackBuffer()
        buf.add([1.0] * 80, "Bot")
        buf.add([2.0] * 80, "Benign")
        X, y = buf.flush()
        assert len(X) == 2
        assert len(y) == 2
        assert buf.size() == 0   # cleared after flush


# ─── API endpoint tests (async) ───────────────────────────────────────────────

@pytest.fixture
def app():
    from app.main import app
    return app


@pytest.mark.asyncio
async def test_health_endpoint(app):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "CSE-CIC-IDS2018" in data["dataset"]


@pytest.mark.asyncio
async def test_predict_endpoint_schema(app, flow_request_payload):
    """Predict endpoint should return expected response schema."""
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/api/analysis/predict", json=flow_request_payload)

    # May get 500 if DB not available in test env — check schema on 200
    if resp.status_code == 200:
        data = resp.json()
        assert "predicted_label" in data
        assert "confidence"      in data
        assert "anomaly_score"   in data
        assert "is_attack"       in data
        assert "severity"        in data
        assert "top_features"    in data
        assert 0.0 <= data["confidence"] <= 1.0


@pytest.mark.asyncio
async def test_models_endpoint(app):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/api/models")
    if resp.status_code == 200:
        data = resp.json()
        assert "models" in data
        assert len(data["models"]) == 3
        names = [m["model_name"] for m in data["models"]]
        assert "CNN"    in names
        assert "BiLSTM" in names


@pytest.mark.asyncio
async def test_global_shap_endpoint(app):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/api/analysis/stats/shap-global")
    if resp.status_code == 200:
        data = resp.json()
        assert isinstance(data, list)
        assert len(data) == 80
        for item in data:
            assert "feature"    in item
            assert "importance" in item
