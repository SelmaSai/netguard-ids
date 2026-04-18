# NetGuard IDS — Detailed Architecture

## 1. Packet Capture Layer

```
Network Interface (eth0/wlan0)
        │
        ▼
┌───────────────────┐
│   Scapy Sniffer   │  ← Promiscuous mode, BPF filters
│   sniffer.py      │
└────────┬──────────┘
         │  Raw Packet objects
         ▼
┌───────────────────┐
│  Packet Buffer    │  ← Thread-safe deque (maxlen=10000)
│  packet_buffer.py │
└────────┬──────────┘
         │
         ▼
  Feature Extraction Layer
```

**Key Design Decisions:**
- Scapy chosen over PyShark for lower-level access and Python-native packet manipulation
- BPF filters reduce CPU load by pre-filtering irrelevant traffic
- Thread-safe circular buffer prevents packet loss during ML inference spikes
- PCAP reader for offline analysis uses same interface as live capture

---

## 2. Feature Extraction Layer

Extracts 41 NSL-KDD compatible features from raw packet streams:

```
Raw Packets (stream)
        │
        ▼
┌──────────────────────────────────────────────┐
│            Feature Extractor                  │
│                                              │
│  Basic Features (9):                         │
│    duration, protocol_type, service, flag,   │
│    src_bytes, dst_bytes, land,               │
│    wrong_fragment, urgent                    │
│                                              │
│  Traffic Features - 2s window (9):           │
│    count, serror_rate, rerror_rate,           │
│    same_srv_rate, diff_srv_rate,             │
│    srv_count, srv_serror_rate,               │
│    srv_rerror_rate, srv_diff_host_rate       │
│                                              │
│  Traffic Features - 100 conn window (10):    │
│    dst_host_count, dst_host_srv_count,       │
│    dst_host_same_srv_rate, ...               │
│                                              │
│  Content Features - domain knowledge (13):  │
│    hot, num_failed_logins, logged_in,        │
│    num_compromised, root_shell, ...          │
└──────────────────────────────────────────────┘
        │
        ▼
  pandas DataFrame (1 row per connection)
```

---

## 3. Data Processing Layer

```
Raw Feature DataFrame
        │
        ▼
┌──────────────────────────┐
│  Categorical Encoding    │  ← protocol_type, service, flag
│  (LabelEncoder / OHE)   │
└────────┬─────────────────┘
         │
         ▼
┌──────────────────────────┐
│  Missing Value Imputation │  ← Median strategy
└────────┬─────────────────┘
         │
         ▼
┌──────────────────────────┐
│  Feature Scaling         │  ← StandardScaler / MinMaxScaler
└────────┬─────────────────┘
         │
         ▼
┌──────────────────────────┐
│  Feature Selection       │  ← SelectKBest / RFE / importance
│  (optional)              │
└────────┬─────────────────┘
         │
         ▼
  numpy array → ML Engine
```

---

## 4. ML Detection Engine

```
                    Feature Vector (41-dim)
                           │
              ┌────────────┼────────────┐
              │            │            │
              ▼            ▼            ▼
    ┌─────────────┐  ┌──────────┐  ┌─────────┐
    │   Random    │  │ XGBoost  │  │   MLP   │
    │   Forest    │  │  Model   │  │(PyTorch)│
    │  (sklearn)  │  │          │  │         │
    └──────┬──────┘  └────┬─────┘  └────┬────┘
           │              │              │
           └──────────────┼──────────────┘
                          │
                          ▼
               ┌──────────────────┐
               │  Soft Voting     │
               │  Ensemble        │
               │  (weighted avg)  │
               └────────┬─────────┘
                        │
                        ▼
               ┌──────────────────┐
               │  Class + Score   │
               │  Normal (0.97)   │
               │  DoS    (0.02)   │
               │  Probe  (0.01)   │
               └──────────────────┘
```

**Attack Classes:**
- 0: NORMAL
- 1: DoS (Denial of Service)
- 2: Probe (Port/Network Scan)
- 3: R2L (Remote to Local)
- 4: U2R (User to Root)
- 5: Brute Force
- 6: Malware/Botnet

---

## 5. Real-Time Inference Engine

```
Packet Buffer
     │
     ▼
┌─────────────────────────────┐
│   Inference Worker Thread   │
│                             │
│   while True:               │
│     batch = buffer.get(32)  │
│     features = extract(batch│
│     scaled = scaler(features│
│     preds = ensemble(scaled)│
│     alert_manager.check(pred│
│     db.store(pred)          │
│     ws_broadcast(pred)      │
└─────────────────────────────┘
     │
     ▼
Alert Queue (Redis)
```

**Performance targets:**
- < 10ms inference latency per batch
- > 1000 connections/second throughput
- Thread-safe model access

---

## 6. Alert & Logging System

```
Detection Result
     │
     ▼
┌──────────────────────────┐
│     Alert Manager        │
│                          │
│  Severity Classification:│
│    CRITICAL (≥0.95)      │──▶ Webhook + Email + DB
│    HIGH     (≥0.85)      │──▶ Webhook + DB
│    MEDIUM   (≥0.70)      │──▶ DB + Log
│    LOW      (<0.70)      │──▶ Log only
└────────────┬─────────────┘
             │
    ┌────────┼────────┐
    ▼        ▼        ▼
┌──────┐  ┌─────┐  ┌──────────┐
│  DB  │  │ Log │  │WebSocket │
│(PG)  │  │File │  │Broadcast │
└──────┘  └─────┘  └──────────┘
```

---

## 7. API Layer

```
FastAPI Application
├── GET  /health
├── POST /api/v1/detect          ← Single connection classification
├── POST /api/v1/detect/batch    ← Batch classification
├── GET  /api/v1/alerts          ← Alert history (paginated)
├── GET  /api/v1/alerts/{id}     ← Alert detail
├── GET  /api/v1/models          ← Model registry
├── POST /api/v1/models/retrain  ← Trigger retraining
├── GET  /api/v1/metrics         ← System + model metrics
└── WS   /ws/stream              ← Real-time alert stream
```

---

## 8. Visualization Dashboard

```
Streamlit Multi-Page App
├── 🔴 Live Monitor
│   ├── Traffic rate chart (last 60s)
│   ├── Attack distribution pie
│   ├── Live alert feed (WebSocket)
│   └── Geo IP map (optional)
├── 📊 Alert History
│   ├── Filterable table (date, type, severity)
│   ├── Time-series attack frequency
│   └── Export to CSV
└── 🤖 Model Metrics
    ├── Confusion matrix
    ├── ROC curves
    ├── Feature importance
    └── Training history
```

---

## Data Flow Summary

```
Network Traffic
      │
      ▼ (Scapy)
Packet Objects ──────────────────────────────────────────────┐
      │                                                       │
      ▼ (feature_extractor.py)                               │
41-dim Feature Vector                                        │
      │                                                       │
      ▼ (normalizer.py)                                      │
Scaled Feature Array                                         │
      │                                                       │
      ▼ (ensemble.py)                                        │
{class: "DoS", confidence: 0.97, scores: {...}}             │
      │                                                       │
      ├──▶ PostgreSQL (alerts table)                         │
      ├──▶ loguru (structured log file)                      │
      ├──▶ WebSocket broadcast → Streamlit                   │
      └──▶ FastAPI response (POST /detect)                   │
                                                             │
PCAP files ──────────────────────────────────────────────────┘
Dataset CSVs ─▶ dataset_loader.py ─▶ (same pipeline above)
```
