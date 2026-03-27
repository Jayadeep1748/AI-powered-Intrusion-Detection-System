"""
app/schemas.py
Pydantic v2 schemas for all API request/response models
"""

from pydantic import BaseModel, Field, field_validator
from typing import Optional, List, Dict, Any
from datetime import datetime
from enum import Enum


class SeverityEnum(str, Enum):
    normal   = "normal"
    low      = "low"
    medium   = "medium"
    high     = "high"
    critical = "critical"


# ─── Network Flow ────────────────────────────────────────────────────────────

class FlowFeatures(BaseModel):
    """All 80 CICFlowMeter features from CSE-CIC-IDS2018."""
    dst_port:         int
    protocol:         int
    flow_duration:    float
    tot_fwd_pkts:     int
    tot_bwd_pkts:     int
    totlen_fwd_pkts:  float
    totlen_bwd_pkts:  float
    fwd_pkt_len_max:  float
    fwd_pkt_len_min:  float
    fwd_pkt_len_mean: float
    fwd_pkt_len_std:  float
    bwd_pkt_len_max:  float
    bwd_pkt_len_min:  float
    bwd_pkt_len_mean: float
    bwd_pkt_len_std:  float
    flow_byts_s:      float
    flow_pkts_s:      float
    flow_iat_mean:    float
    flow_iat_std:     float
    flow_iat_max:     float
    flow_iat_min:     float
    fwd_iat_tot:      float
    fwd_iat_mean:     float
    fwd_iat_std:      float
    fwd_iat_max:      float
    fwd_iat_min:      float
    bwd_iat_tot:      float
    bwd_iat_mean:     float
    bwd_iat_std:      float
    bwd_iat_max:      float
    bwd_iat_min:      float
    fwd_psh_flags:    int
    bwd_psh_flags:    int
    fwd_urg_flags:    int
    bwd_urg_flags:    int
    fwd_header_len:   int
    bwd_header_len:   int
    fwd_pkts_s:       float
    bwd_pkts_s:       float
    pkt_len_min:      float
    pkt_len_max:      float
    pkt_len_mean:     float
    pkt_len_std:      float
    pkt_len_var:      float
    fin_flag_cnt:     int
    syn_flag_cnt:     int
    rst_flag_cnt:     int
    psh_flag_cnt:     int
    ack_flag_cnt:     int
    urg_flag_cnt:     int
    cwe_flag_count:   int
    ece_flag_cnt:     int
    down_up_ratio:    float
    pkt_size_avg:     float
    fwd_seg_size_avg: float
    bwd_seg_size_avg: float
    fwd_byts_b_avg:   float
    fwd_pkts_b_avg:   float
    fwd_blk_rate_avg: float
    bwd_byts_b_avg:   float
    bwd_pkts_b_avg:   float
    bwd_blk_rate_avg: float
    subflow_fwd_pkts: int
    subflow_fwd_byts: int
    subflow_bwd_pkts: int
    subflow_bwd_byts: int
    init_fwd_win_byts: int
    init_bwd_win_byts: int
    fwd_act_data_pkts: int
    fwd_seg_size_min:  int
    active_mean:       float
    active_std:        float
    active_max:        float
    active_min:        float
    idle_mean:         float
    idle_std:          float
    idle_max:          float
    idle_min:          float

    class Config:
        populate_by_name = True


class FlowIngestRequest(BaseModel):
    src_ip:   str
    dst_ip:   str
    src_port: int
    dst_port: int
    features: FlowFeatures


class FlowPredictionResponse(BaseModel):
    flow_id:         int
    predicted_label: str
    confidence:      float = Field(ge=0, le=1)
    anomaly_score:   float = Field(ge=0, le=1)
    is_attack:       bool
    severity:        SeverityEnum
    top_features:    List[Dict[str, Any]]
    alert_id:        Optional[int] = None


# ─── Alert ───────────────────────────────────────────────────────────────────

class AlertBase(BaseModel):
    src_ip:       str
    dst_ip:       str
    src_port:     Optional[int]
    dst_port:     Optional[int]
    protocol:     Optional[str]
    attack_type:  str
    severity:     SeverityEnum
    confidence:   float
    anomaly_score: float
    description:  Optional[str]
    top_features: Optional[List[Dict[str, Any]]]


class AlertResponse(AlertBase):
    id:              int
    created_at:      datetime
    flow_id:         Optional[int]
    is_acknowledged: bool
    response_action: Optional[str]

    class Config:
        from_attributes = True


class AlertAcknowledgeRequest(BaseModel):
    acknowledged_by: str
    response_action: Optional[str] = None


class AlertListResponse(BaseModel):
    total:   int
    alerts:  List[AlertResponse]
    page:    int
    size:    int


# ─── Dashboard ───────────────────────────────────────────────────────────────

class DashboardMetrics(BaseModel):
    total_flows:        int
    attack_flows:       int
    benign_flows:       int
    active_alerts:      int
    model_f1:           float
    avg_latency_ms:     float
    flows_per_second:   float
    attack_rate_pct:    float


class AttackDistribution(BaseModel):
    label:  str
    count:  int
    pct:    float
    color:  str


class DailyFlowStat(BaseModel):
    date:          str
    total_flows:   int
    attack_flows:  int
    benign_flows:  int
    top_attack:    Optional[str]


class DashboardResponse(BaseModel):
    metrics:      DashboardMetrics
    distribution: List[AttackDistribution]
    daily_stats:  List[DailyFlowStat]
    recent_alerts: List[AlertResponse]


# ─── Traffic ─────────────────────────────────────────────────────────────────

class TrafficWindow(BaseModel):
    timestamp:     datetime
    benign_count:  int
    attack_count:  int
    anomaly_score: float
    bytes_per_s:   float
    pkts_per_s:    float


class LiveTrafficResponse(BaseModel):
    windows:         List[TrafficWindow]
    current_anomaly: float
    top_src_ips:     List[Dict[str, Any]]
    protocol_dist:   Dict[str, int]


# ─── Model Performance ────────────────────────────────────────────────────────

class EpochMetric(BaseModel):
    epoch:    int
    accuracy: float
    val_acc:  float
    loss:     float
    val_loss: float


class ModelReport(BaseModel):
    model_name:       str
    version:          str
    accuracy:         float
    precision:        float
    recall:           float
    f1_score:         float
    auc_roc:          float
    per_class_f1:     Dict[str, float]
    confusion_matrix: List[List[int]]
    epoch_history:    List[EpochMetric]
    training_time_s:  float


class ModelComparisonResponse(BaseModel):
    models: List[ModelReport]


# ─── Analysis / Inference ────────────────────────────────────────────────────

class BatchInferenceRequest(BaseModel):
    flows: List[FlowIngestRequest] = Field(max_length=1000)


class BatchInferenceResponse(BaseModel):
    results:       List[FlowPredictionResponse]
    total:         int
    attack_count:  int
    latency_ms:    float


class SHAPExplanation(BaseModel):
    flow_id:         int
    predicted_label: str
    shap_values:     Dict[str, float]
    base_value:      float
    top_features:    List[Dict[str, Any]]   # [{feature, value, shap, direction}]
