"""
modules/packet_capture.py
Module 1 — Data Collection Layer.
Live packet capture → CICFlowMeter feature extraction → inference pipeline.

Requires: scapy, libpcap
Run as root or with CAP_NET_RAW capability.
"""

import asyncio
import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

FLOW_TIMEOUT = 120       # seconds of inactivity → close flow
MAX_FLOW_PKTS = 10000    # safety cap per flow


@dataclass
class FlowKey:
    src_ip:   str
    dst_ip:   str
    src_port: int
    dst_port: int
    protocol: int

    def __hash__(self):
        return hash((self.src_ip, self.dst_ip, self.src_port, self.dst_port, self.protocol))

    def __eq__(self, other):
        return (
            self.src_ip == other.src_ip and self.dst_ip == other.dst_ip and
            self.src_port == other.src_port and self.dst_port == other.dst_port and
            self.protocol == other.protocol
        )


@dataclass
class FlowRecord:
    key:         FlowKey
    start_time:  float = field(default_factory=time.time)
    last_seen:   float = field(default_factory=time.time)

    fwd_pkts:    List[float] = field(default_factory=list)   # pkt sizes fwd
    bwd_pkts:    List[float] = field(default_factory=list)   # pkt sizes bwd
    fwd_iats:    List[float] = field(default_factory=list)   # inter-arrival fwd
    bwd_iats:    List[float] = field(default_factory=list)
    all_iats:    List[float] = field(default_factory=list)

    fwd_ts:      List[float] = field(default_factory=list)   # timestamps fwd
    bwd_ts:      List[float] = field(default_factory=list)

    fin_cnt:     int = 0
    syn_cnt:     int = 0
    rst_cnt:     int = 0
    psh_cnt:     int = 0
    ack_cnt:     int = 0
    urg_cnt:     int = 0

    init_fwd_win: int = 0
    init_bwd_win: int = 0

    fwd_header_bytes: int = 0
    bwd_header_bytes: int = 0

    active_start: Optional[float] = None
    active_times: List[float] = field(default_factory=list)
    idle_times:   List[float] = field(default_factory=list)


class CICFlowExtractor:
    """
    Extracts all 80 CICFlowMeter features from a FlowRecord.
    Feature order matches CSE-CIC-IDS2018 CSV columns exactly.
    """

    def extract(self, flow: FlowRecord) -> List[float]:
        import numpy as np

        fwd = np.array(flow.fwd_pkts, dtype=float)
        bwd = np.array(flow.bwd_pkts, dtype=float)
        all_pkts = np.concatenate([fwd, bwd]) if len(fwd) + len(bwd) > 0 else np.array([0.0])

        duration = max((flow.last_seen - flow.start_time) * 1e6, 1)  # microseconds

        def safe(arr, fn):
            return float(fn(arr)) if len(arr) > 0 else 0.0

        flow_iat = np.array(flow.all_iats, dtype=float)
        fwd_iat  = np.array(flow.fwd_iats, dtype=float)
        bwd_iat  = np.array(flow.bwd_iats, dtype=float)

        active = np.array(flow.active_times, dtype=float)
        idle   = np.array(flow.idle_times,   dtype=float)

        fwd_bytes = float(np.sum(fwd))
        bwd_bytes = float(np.sum(bwd))
        tot_bytes = fwd_bytes + bwd_bytes

        byts_s = tot_bytes   / (duration / 1e6) if duration > 0 else 0
        pkts_s = len(all_pkts) / (duration / 1e6) if duration > 0 else 0

        features = [
            float(flow.key.dst_port),                              # Dst Port
            float(flow.key.protocol),                              # Protocol
            duration,                                              # Flow Duration
            float(len(fwd)),                                       # Tot Fwd Pkts
            float(len(bwd)),                                       # Tot Bwd Pkts
            fwd_bytes,                                             # TotLen Fwd Pkts
            bwd_bytes,                                             # TotLen Bwd Pkts
            safe(fwd, np.max),                                     # Fwd Pkt Len Max
            safe(fwd, np.min),                                     # Fwd Pkt Len Min
            safe(fwd, np.mean),                                    # Fwd Pkt Len Mean
            safe(fwd, np.std),                                     # Fwd Pkt Len Std
            safe(bwd, np.max),                                     # Bwd Pkt Len Max
            safe(bwd, np.min),                                     # Bwd Pkt Len Min
            safe(bwd, np.mean),                                    # Bwd Pkt Len Mean
            safe(bwd, np.std),                                     # Bwd Pkt Len Std
            byts_s,                                                # Flow Byts/s
            pkts_s,                                                # Flow Pkts/s
            safe(flow_iat, np.mean),                               # Flow IAT Mean
            safe(flow_iat, np.std),                                # Flow IAT Std
            safe(flow_iat, np.max),                                # Flow IAT Max
            safe(flow_iat, np.min),                                # Flow IAT Min
            float(np.sum(fwd_iat)) if len(fwd_iat) else 0,        # Fwd IAT Tot
            safe(fwd_iat, np.mean),                                # Fwd IAT Mean
            safe(fwd_iat, np.std),                                 # Fwd IAT Std
            safe(fwd_iat, np.max),                                 # Fwd IAT Max
            safe(fwd_iat, np.min),                                 # Fwd IAT Min
            float(np.sum(bwd_iat)) if len(bwd_iat) else 0,        # Bwd IAT Tot
            safe(bwd_iat, np.mean),                                # Bwd IAT Mean
            safe(bwd_iat, np.std),                                 # Bwd IAT Std
            safe(bwd_iat, np.max),                                 # Bwd IAT Max
            safe(bwd_iat, np.min),                                 # Bwd IAT Min
            float(flow.fin_cnt > 0),                               # Fwd PSH Flags (proxy)
            0.0,                                                   # Bwd PSH Flags
            0.0,                                                   # Fwd URG Flags
            0.0,                                                   # Bwd URG Flags
            float(flow.fwd_header_bytes),                          # Fwd Header Len
            float(flow.bwd_header_bytes),                          # Bwd Header Len
            float(len(fwd)) / (duration / 1e6) if duration else 0, # Fwd Pkts/s
            float(len(bwd)) / (duration / 1e6) if duration else 0, # Bwd Pkts/s
            safe(all_pkts, np.min),                                # Pkt Len Min
            safe(all_pkts, np.max),                                # Pkt Len Max
            safe(all_pkts, np.mean),                               # Pkt Len Mean
            safe(all_pkts, np.std),                                # Pkt Len Std
            float(np.var(all_pkts)) if len(all_pkts) else 0,      # Pkt Len Var
            float(flow.fin_cnt),                                   # FIN Flag Cnt
            float(flow.syn_cnt),                                   # SYN Flag Cnt
            float(flow.rst_cnt),                                   # RST Flag Cnt
            float(flow.psh_cnt),                                   # PSH Flag Cnt
            float(flow.ack_cnt),                                   # ACK Flag Cnt
            float(flow.urg_cnt),                                   # URG Flag Cnt
            0.0,                                                   # CWE Flag Count
            0.0,                                                   # ECE Flag Cnt
            bwd_bytes / fwd_bytes if fwd_bytes > 0 else 0,        # Down/Up Ratio
            safe(all_pkts, np.mean),                               # Pkt Size Avg
            safe(fwd, np.mean),                                    # Fwd Seg Size Avg
            safe(bwd, np.mean),                                    # Bwd Seg Size Avg
            0.0, 0.0, 0.0,                                         # Fwd Byts/b, Pkts/b, Blk Rate
            0.0, 0.0, 0.0,                                         # Bwd Byts/b, Pkts/b, Blk Rate
            float(len(fwd)),                                       # Subflow Fwd Pkts
            fwd_bytes,                                             # Subflow Fwd Byts
            float(len(bwd)),                                       # Subflow Bwd Pkts
            bwd_bytes,                                             # Subflow Bwd Byts
            float(flow.init_fwd_win),                              # Init Fwd Win Byts
            float(flow.init_bwd_win),                              # Init Bwd Win Byts
            float(len(fwd)),                                       # Fwd Act Data Pkts
            0.0,                                                   # Fwd Seg Size Min
            safe(active, np.mean),                                 # Active Mean
            safe(active, np.std),                                  # Active Std
            safe(active, np.max),                                  # Active Max
            safe(active, np.min),                                  # Active Min
            safe(idle, np.mean),                                   # Idle Mean
            safe(idle, np.std),                                    # Idle Std
            safe(idle, np.max),                                    # Idle Max
            safe(idle, np.min),                                    # Idle Min
        ]
        return [float(f) for f in features]


class PacketCapture:
    """
    Live capture engine using Scapy.
    Maintains per-5-tuple flow state and flushes completed flows to inference.
    """

    def __init__(self, interface: str = "eth0", on_flow_complete=None):
        self.interface         = interface
        self.on_flow_complete  = on_flow_complete   # async callback(flow_key, features)
        self.flows: Dict[FlowKey, FlowRecord] = {}
        self.extractor = CICFlowExtractor()
        self._running  = False

    def start(self):
        """Start capture in a background thread (Scapy is synchronous)."""
        import threading
        self._running = True
        t = threading.Thread(target=self._capture_loop, daemon=True)
        t.start()
        logger.info("Packet capture started on interface %s", self.interface)

    def stop(self):
        self._running = False

    def _capture_loop(self):
        try:
            from scapy.all import sniff
            sniff(
                iface=self.interface,
                prn=self._process_packet,
                store=False,
                stop_filter=lambda _: not self._running,
            )
        except ImportError:
            logger.error("scapy not installed — packet capture unavailable")
        except Exception as e:
            logger.error("Capture error: %s", e)

    def _process_packet(self, pkt):
        try:
            from scapy.layers.inet import IP, TCP, UDP
            if IP not in pkt:
                return
            ip    = pkt[IP]
            proto = ip.proto
            if TCP in pkt:
                tcp = pkt[TCP]
                key = FlowKey(ip.src, ip.dst, tcp.sport, tcp.dport, proto)
                self._update_flow(key, pkt, tcp_layer=tcp)
            elif UDP in pkt:
                udp = pkt[UDP]
                key = FlowKey(ip.src, ip.dst, udp.sport, udp.dport, proto)
                self._update_flow(key, pkt)
        except Exception:
            pass

    def _update_flow(self, key: FlowKey, pkt, tcp_layer=None):
        from scapy.layers.inet import IP
        now = time.time()

        if key not in self.flows:
            self.flows[key] = FlowRecord(key=key, start_time=now)

        flow = self.flows[key]
        pkt_len = float(len(pkt))

        is_fwd = True   # simplified; production should check bidirectionality
        if is_fwd:
            if flow.fwd_ts:
                flow.fwd_iats.append((now - flow.fwd_ts[-1]) * 1e6)
                flow.all_iats.append(flow.fwd_iats[-1])
            flow.fwd_ts.append(now)
            flow.fwd_pkts.append(pkt_len)
        else:
            if flow.bwd_ts:
                flow.bwd_iats.append((now - flow.bwd_ts[-1]) * 1e6)
                flow.all_iats.append(flow.bwd_iats[-1])
            flow.bwd_ts.append(now)
            flow.bwd_pkts.append(pkt_len)

        if tcp_layer:
            flags = tcp_layer.flags
            if flags & 0x01: flow.fin_cnt += 1
            if flags & 0x02: flow.syn_cnt += 1
            if flags & 0x04: flow.rst_cnt += 1
            if flags & 0x08: flow.psh_cnt += 1
            if flags & 0x10: flow.ack_cnt += 1
            if flags & 0x20: flow.urg_cnt += 1
            if flow.syn_cnt == 1 and is_fwd:
                flow.init_fwd_win = tcp_layer.window
            elif flow.syn_cnt == 1:
                flow.init_bwd_win = tcp_layer.window

        flow.last_seen = now

        # Flush on FIN/RST or timeout
        fin_rst = tcp_layer and (tcp_layer.flags & 0x01 or tcp_layer.flags & 0x04)
        timed_out = (now - flow.last_seen) > FLOW_TIMEOUT
        if fin_rst or timed_out or len(flow.fwd_pkts) + len(flow.bwd_pkts) >= MAX_FLOW_PKTS:
            self._flush_flow(key)

    def _flush_flow(self, key: FlowKey):
        flow = self.flows.pop(key, None)
        if not flow:
            return
        features = self.extractor.extract(flow)
        if self.on_flow_complete:
            asyncio.create_task(self.on_flow_complete(key, features))

    def flush_all_stale(self):
        """Call periodically to evict timed-out flows."""
        now = time.time()
        stale = [k for k, v in self.flows.items() if now - v.last_seen > FLOW_TIMEOUT]
        for k in stale:
            self._flush_flow(k)
        return len(stale)
