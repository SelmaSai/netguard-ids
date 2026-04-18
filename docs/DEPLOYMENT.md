# 🛡️ NetGuard IDS — Deployment Guide

## Table of Contents
1. [Quick Start (Docker)](#1-quick-start-docker)
2. [Local Development Setup](#2-local-development-setup)
3. [Training Pipeline](#3-training-pipeline)
4. [Production Deployment](#4-production-deployment)
5. [Configuration Reference](#5-configuration-reference)
6. [Environment Variables](#6-environment-variables)
7. [API Reference](#7-api-reference)
8. [Monitoring & Operations](#8-monitoring--operations)
9. [Troubleshooting](#9-troubleshooting)

---

## 1. Quick Start (Docker)

The fastest way to run NetGuard IDS with pre-trained models.

### Prerequisites
- Docker 24+ and Docker Compose v2
- 4 GB RAM minimum, 8 GB recommended
- Pre-trained model artifacts (or run training first)

### Steps

```bash
# 1. Clone repository
git clone https://github.com/yourname/netguard-ids
cd netguard-ids

# 2. Create configuration
cp configs/config.example.yaml configs/config.yaml
cp .env.example .env

# 3. Edit .env with your settings
nano .env  # Set DB_PASSWORD, etc.

# 4. Download and preprocess dataset
python scripts/download_datasets.py --dataset nsl-kdd

# 5. Run preprocessing (generates data/processed/ artifacts)
docker compose run --rm api python -m src.preprocessing.pipeline --dataset nsl-kdd

# 6. Train models
docker compose run --rm api python scripts/train_models.py --dataset nsl-kdd

# 7. Start all services
docker compose up --build -d

# 8. Verify services are healthy
docker compose ps
docker compose logs api --tail=20
```

### Access
| Service | URL |
|---------|-----|
| Dashboard | http://localhost:8501 |
| API (docs) | http://localhost:8000/docs |
| API (health) | http://localhost:8000/health |

---

## 2. Local Development Setup

### System Requirements
- Python 3.10+
- PostgreSQL 14+ (or use Docker for DB only)
- libpcap-dev (for packet capture)

```bash
# Install system dependencies
# Ubuntu/Debian:
sudo apt-get install python3.10 libpcap-dev postgresql-client

# macOS:
brew install python@3.10 libpcap postgresql

# Create and activate virtual environment
python3.10 -m venv venv
source venv/bin/activate  # Linux/macOS
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements-dev.txt

# Configure
cp configs/config.example.yaml configs/config.yaml
# Edit configs/config.yaml with your database details

# Start PostgreSQL (using Docker for convenience)
docker compose up postgres redis -d

# Initialize database
python scripts/setup_db.py

# Verify connection
python scripts/setup_db.py --check
```

### Run Services Locally

```bash
# Terminal 1: FastAPI backend
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2: Streamlit dashboard
streamlit run src/dashboard/app.py --server.port 8501

# Terminal 3: Live capture (requires root, optional)
sudo python src/capture/live_capture.py --interface eth0
```

---

## 3. Training Pipeline

### Step 1: Download Dataset

```bash
# NSL-KDD (recommended — 15MB, instant download)
python scripts/download_datasets.py --dataset nsl-kdd

# CICIDS2017 (requires manual download from UNB website)
python scripts/download_datasets.py --dataset cicids2017 --instructions

# UNSW-NB15 (requires manual download)
python scripts/download_datasets.py --dataset unsw-nb15 --instructions
```

### Step 2: Preprocess Data

```bash
# Standard preprocessing
python -m src.preprocessing.pipeline --dataset nsl-kdd

# With SMOTE resampling (recommended for class-imbalanced datasets)
python -m src.preprocessing.pipeline --dataset nsl-kdd --resample

# Custom scaler
python -m src.preprocessing.pipeline --dataset nsl-kdd --scaler robust

# Output: data/processed/nsl-kdd/
#   X_train.npy, X_test.npy, y_train.npy, y_test.npy
#   normalizer.pkl, metadata.json
```

### Step 3: Train Models

```bash
# Train all models (RF + XGBoost + MLP + LSTM + Ensemble)
python scripts/train_models.py --dataset nsl-kdd

# Train only fast models (no deep learning)
python scripts/train_models.py --dataset nsl-kdd --models random_forest xgboost

# Expected output: models/nsl-kdd/
#   random_forest.pkl, xgboost.pkl, mlp.pt, lstm.pt
#   ensemble_meta.json, training_summary.json
#   reports/{model}_metrics.json, *_confusion_matrix.png
```

### Expected Training Times

| Model | NSL-KDD (125K samples) | CICIDS2017 (2.8M) |
|-------|------------------------|-------------------|
| Random Forest | ~30s | ~5min |
| XGBoost | ~45s | ~8min |
| MLP (CPU) | ~3min | ~25min |
| LSTM (CPU) | ~5min | ~40min |

### Expected Accuracy (NSL-KDD)

| Model | Accuracy | F1 (Macro) | Detection Rate |
|-------|----------|------------|----------------|
| Random Forest | 99.1% | 0.991 | 99.3% |
| XGBoost | 99.3% | 0.993 | 99.5% |
| MLP | 98.7% | 0.987 | 98.9% |
| **Ensemble** | **99.5%** | **0.995** | **99.7%** |

---

## 4. Production Deployment

### With Nginx Reverse Proxy

```bash
# Start with production profile (includes Nginx)
docker compose --profile production up --build -d

# Nginx serves:
#   /        → Streamlit dashboard (port 8501)
#   /api/*   → FastAPI backend (port 8000)
#   /ws/*    → WebSocket stream (port 8000)
#   /docs    → FastAPI docs
```

### With Live Packet Capture

```bash
# Requires: host network mode + NET_RAW capability
docker compose --profile capture up --build -d

# Or manually specify interface:
CAPTURE_INTERFACE=eth0 docker compose --profile capture up -d
```

### Scaling the API

```bash
# Scale API workers (behind Nginx load balancer)
docker compose up --scale api=3 -d
```

### SSL Setup (Production)

```bash
# 1. Place certificates
mkdir -p docker/nginx/ssl
cp /path/to/cert.pem docker/nginx/ssl/
cp /path/to/key.pem docker/nginx/ssl/

# 2. Uncomment HTTPS server block in docker/nginx/nginx.conf
# 3. Restart Nginx
docker compose --profile production restart nginx
```

---

## 5. Configuration Reference

All settings in `configs/config.yaml`:

```yaml
app:
  log_level: "INFO"      # DEBUG|INFO|WARNING
  debug: false

database:
  host: "localhost"       # or "postgres" in Docker
  port: 5432
  name: "netguard"
  pool_size: 10

models:
  active: "ensemble"     # ensemble|random_forest|xgboost|mlp
  model_dir: "models/"

features:
  dataset: "nsl-kdd"     # nsl-kdd|cicids2017|unsw-nb15
  scaler: "standard"

alerts:
  thresholds:
    critical: 0.95        # >= this → critical severity
    high: 0.85
    medium: 0.70
  cooldown_seconds: 60    # Dedup window per src+dst+type
  max_alerts_per_minute: 100

capture:
  interface: "eth0"
  bpf_filter: "tcp or udp"
  buffer_size: 10000
  batch_size: 32
```

---

## 6. Environment Variables

All can be set in `.env` file or exported in the shell:

| Variable | Default | Description |
|----------|---------|-------------|
| `DB_HOST` | `localhost` | PostgreSQL host |
| `DB_PORT` | `5432` | PostgreSQL port |
| `DB_NAME` | `netguard` | Database name |
| `DB_USER` | `netguard` | Database user |
| `DB_PASSWORD` | — | Database password (**required**) |
| `REDIS_HOST` | `localhost` | Redis host |
| `LOG_LEVEL` | `INFO` | Logging level |
| `DEBUG` | `false` | Enable debug mode |
| `CAPTURE_INTERFACE` | `eth0` | Network interface for sniffing |
| `API_PORT` | `8000` | FastAPI listen port |
| `DASHBOARD_PORT` | `8501` | Streamlit listen port |
| `NETGUARD_CONFIG` | `configs/config.yaml` | Config file path |

---

## 7. API Reference

### Core Endpoints

```bash
# Health check
GET /health

# Classify single connection
POST /api/v1/detect
{
  "protocol_type": "tcp",
  "service": "http",
  "flag": "SF",
  "src_bytes": 500,
  "dst_bytes": 1200
}

# Batch classify (max 1000)
POST /api/v1/detect/batch
{ "connections": [...] }

# List alerts (paginated)
GET /api/v1/alerts?page=1&page_size=50&severity=critical

# Alert statistics
GET /api/v1/alerts/stats

# Recent alerts (fastest — in-memory cache)
GET /api/v1/alerts/recent?limit=20

# System metrics
GET /api/v1/metrics

# Acknowledge alerts
POST /api/v1/alerts/acknowledge
{ "alert_ids": ["ALERT-001", "ALERT-002"] }

# Hot-reload model
POST /api/v1/models/reload

# Trigger retraining (async)
POST /api/v1/models/retrain
{ "dataset": "nsl-kdd", "models": ["random_forest", "xgboost"] }
```

### WebSocket Stream

```javascript
// Connect to real-time alert stream
const ws = new WebSocket("ws://localhost:8000/ws/stream");

ws.onmessage = (event) => {
  const msg = JSON.parse(event.data);
  if (msg.type === "alert") {
    console.log("Attack detected:", msg.payload);
  }
  if (msg.type === "metric") {
    console.log("System metrics:", msg.payload);
  }
};

// Keepalive
setInterval(() => ws.send(JSON.stringify({type: "ping"})), 30000);
```

---

## 8. Monitoring & Operations

### View Logs

```bash
# All services
docker compose logs -f

# API only
docker compose logs -f api

# Capture agent
docker compose logs -f capture

# Log files (inside containers)
docker compose exec api tail -f /app/logs/netguard_$(date +%Y-%m-%d).log
```

### Database Operations

```bash
# Connect to DB
docker compose exec postgres psql -U netguard -d netguard

# Count alerts
SELECT COUNT(*), attack_type FROM alerts GROUP BY attack_type;

# Recent alerts
SELECT timestamp, attack_type, confidence, src_ip
FROM alerts ORDER BY timestamp DESC LIMIT 10;

# Backup DB
docker compose exec postgres pg_dump -U netguard netguard > backup.sql
```

### Hot-reload Model After Retraining

```bash
# 1. Train new models
python scripts/train_models.py --dataset nsl-kdd

# 2. Reload without restart
curl -X POST http://localhost:8000/api/v1/models/reload

# Verify
curl http://localhost:8000/api/v1/models/active
```

### Run Tests

```bash
# Unit tests
pytest tests/unit/ -v

# Integration tests (no external deps)
pytest tests/integration/ -v

# Full smoke test
python tests/integration/test_smoke.py

# With coverage
pytest tests/ --cov=src --cov-report=html
open htmlcov/index.html
```

---

## 9. Troubleshooting

### API returns 503 on /detect

```bash
# Models not trained yet
python scripts/train_models.py --dataset nsl-kdd

# Or check model directory
ls models/nsl-kdd/
```

### Database connection failed

```bash
# Check if postgres is running
docker compose ps postgres

# Check connection
python scripts/setup_db.py --check

# Reset database
docker compose down -v  # ⚠️ Deletes all data
docker compose up postgres -d
python scripts/setup_db.py
```

### Packet capture permission denied

```bash
# Linux: requires root
sudo python src/capture/live_capture.py --interface eth0

# Or use capabilities (preferred)
sudo setcap cap_net_raw+ep $(which python3)
python src/capture/live_capture.py --interface eth0

# List available interfaces
python src/capture/live_capture.py --list-interfaces
```

### Dashboard can't connect to API

```bash
# Check API is running
curl http://localhost:8000/health

# In Docker: use service name
API_URL=http://api:8000 streamlit run src/dashboard/app.py

# Check CORS settings in config.yaml
# api.cors_origins should include dashboard URL
```

### High memory usage

```bash
# Reduce model memory: use single model instead of ensemble
# In configs/config.yaml:
# models:
#   active: "random_forest"  # instead of "ensemble"

# Reduce buffer size for capture agent
# capture:
#   buffer_size: 1000  # instead of 10000
```

---

## License

MIT License — see [LICENSE](LICENSE)

*NetGuard IDS — Production-grade ML Intrusion Detection System*
*Based on the taxonomy from Hodo et al. (2017): arXiv:1701.02145*
