# AI-IDS Backend — CSE-CIC-IDS2018

Production-ready FastAPI backend for the AI-Powered Intrusion Detection System
using the **CSE-CIC-IDS2018** dataset (Canadian Institute for Cybersecurity).

---

## Architecture

```
ids_backend/
├── app/
│   ├── main.py                  # FastAPI app, CORS, lifespan
│   ├── schemas.py               # Pydantic v2 request/response models
│   ├── core/
│   │   └── events.py            # Startup / shutdown handlers
│   ├── db/
│   │   ├── models.py            # SQLAlchemy ORM (NetworkFlow, Alert, ...)
│   │   └── session.py           # Async engine + session factory
│   └── routers/
│       ├── dashboard.py         # GET /api/dashboard
│       ├── traffic.py           # GET /api/traffic  +  WS /api/traffic/ws
│       ├── models.py            # GET /api/models
│       ├── alerts.py            # CRUD /api/alerts
│       └── analysis.py         # POST /api/analysis/predict[/batch]
│                                # GET  /api/analysis/explain/{flow_id}
│                                # GET  /api/analysis/stats/shap-global
├── modules/
│   ├── model_engine.py          # CNN / BiLSTM / Hybrid inference
│   ├── preprocessor.py          # CIC-IDS2018 cleaning + feature extraction
│   ├── explainer.py             # SHAP explainability (Module 6)
│   ├── alert_manager.py         # Alert lifecycle + SIEM dispatch (Module 5)
│   ├── packet_capture.py        # Live capture + CICFlowMeter (Module 1)
│   └── continuous_learner.py    # Drift detection + retraining (Module 7)
├── utils/
│   └── train.py                 # Model training CLI
├── config/
│   └── settings.py              # Pydantic-settings config + label maps
├── tests/
│   └── test_ids_backend.py      # Pytest suite (40+ tests)
├── alembic/
│   └── env.py                   # Async Alembic migrations
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## Dataset — CSE-CIC-IDS2018

| Property | Value |
|---|---|
| Source | Canadian Institute for Cybersecurity |
| Capture period | Feb 14 – Mar 2, 2018 (10 days) |
| Total flows | ~16.2 million |
| Features | 80 (CICFlowMeter) |
| Attack categories | 14 |

**Attack categories:**
`Benign`, `Brute Force-Web`, `Brute Force-XSS`, `SQL Injection`,
`FTP-BruteForce`, `SSH-Bruteforce`, `DoS attacks-GoldenEye`,
`DoS attacks-Hulk`, `DoS attacks-Slowhttptest`, `DoS attacks-SlowLoris`,
`DDoS attack-LOIC-HTTP`, `DDoS attack-HOIC`, `Infiltration`, `Bot`

Download: https://www.unb.ca/cic/datasets/ids-2018.html

Place CSV files in `data/cic_ids2018/`.

---

## Quick Start

### 1. Clone and configure
```bash
git clone <repo>
cd ids_backend
cp .env.example .env   # edit DATABASE_URL, REDIS_URL
```

### 2. Docker (recommended)
```bash
docker-compose up -d
# API available at http://localhost:8000
# Docs at http://localhost:8000/docs
```

### 3. Local dev
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Start PostgreSQL and Redis (or use Docker for just those)
docker-compose up -d db redis

# Run migrations
alembic upgrade head

# Start server
uvicorn app.main:app --reload --port 8000
```

---

## Training Models

```bash
# Train hybrid CNN+BiLSTM (recommended)
python utils/train.py \
  --model hybrid \
  --data-dir data/cic_ids2018 \
  --output-dir models/saved \
  --epochs 50 \
  --batch-size 512 \
  --smote          # apply SMOTE for class imbalance

# Train CNN only
python utils/train.py --model cnn --epochs 30

# Train BiLSTM only
python utils/train.py --model bilstm --epochs 40
```

Saved artefacts:
- `models/saved/hybrid_ids2018.h5`
- `models/saved/scaler.pkl`
- `models/saved/label_encoder.pkl`

---

## API Reference

### Health
```
GET /health
→ {"status":"ok","version":"1.0.0","dataset":"CSE-CIC-IDS2018"}
```

### Dashboard
```
GET /api/dashboard
→ DashboardResponse (metrics, attack distribution, recent alerts)
```

### Traffic
```
GET  /api/traffic?window_minutes=60   → LiveTrafficResponse
WS   /api/traffic/ws                  → streaming JSON every 2s
```

### Analysis / Inference
```
POST /api/analysis/predict
Body: FlowIngestRequest (src_ip, dst_ip, 80 CIC features)
→ FlowPredictionResponse (label, confidence, anomaly_score, SHAP top features)

POST /api/analysis/predict/batch
Body: {flows: [...]}  max 1000 flows
→ BatchInferenceResponse

GET /api/analysis/explain/{flow_id}
→ SHAPExplanation (all 80 SHAP values + top-10 features)

GET /api/analysis/stats/shap-global
→ Global feature importance (80 features ranked)
```

### Alerts
```
GET    /api/alerts?page=1&size=20&severity=critical&unack_only=true
GET    /api/alerts/{id}
PATCH  /api/alerts/{id}/acknowledge   Body: {acknowledged_by, response_action}
DELETE /api/alerts/{id}
```

### Models
```
GET /api/models
→ ModelComparisonResponse (CNN, BiLSTM, Hybrid — F1, confusion matrix, epochs)
```

---

## Example: Single Flow Prediction

```bash
curl -X POST http://localhost:8000/api/analysis/predict \
  -H "Content-Type: application/json" \
  -d '{
    "src_ip": "192.168.1.100",
    "dst_ip": "10.0.0.5",
    "src_port": 54321,
    "dst_port": 80,
    "features": {
      "dst_port": 80,
      "protocol": 6,
      "flow_duration": 45832,
      "tot_fwd_pkts": 5000,
      "tot_bwd_pkts": 10,
      "flow_byts_s": 1000000,
      "flow_pkts_s": 50000,
      ...
    }
  }'
```

Response:
```json
{
  "flow_id": 1,
  "predicted_label": "DoS attacks-Hulk",
  "confidence": 0.9821,
  "anomaly_score": 0.9821,
  "is_attack": true,
  "severity": "critical",
  "top_features": [
    {"feature": "Flow Duration", "shap": 0.412, "direction": "increase"},
    {"feature": "Tot Fwd Pkts",  "shap": 0.387, "direction": "increase"}
  ],
  "alert_id": 42
}
```

---

## Running Tests

```bash
pip install pytest pytest-asyncio
pytest tests/ -v --tb=short
```

---

## 7-Module Architecture Mapping

| Module | Code Location |
|---|---|
| 1. Data Collection | `modules/packet_capture.py` |
| 2. Data Cleaning & Preparation | `modules/preprocessor.py` |
| 3. Model Training & Learning | `utils/train.py` + `modules/model_engine.py` |
| 4. Real-Time Threat Detection | `app/routers/analysis.py` + WebSocket |
| 5. Alerting & Response | `modules/alert_manager.py` + `app/routers/alerts.py` |
| 6. Explainability & Transparency | `modules/explainer.py` |
| 7. Continuous Improvement | `modules/continuous_learner.py` |

---

## Environment Variables (`.env`)

```
APP_ENV=development
DATABASE_URL=postgresql+asyncpg://ids_user:ids_pass@localhost:5432/ids_db
REDIS_URL=redis://localhost:6379/0
MODEL_DIR=models/saved
CAPTURE_INTERFACE=eth0
INFERENCE_THRESHOLD=0.5
ANOMALY_THRESHOLD=0.6
ALLOWED_ORIGINS=["http://localhost:3000"]
```
