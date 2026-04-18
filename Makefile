# NetGuard IDS — Makefile
# Common development and deployment commands

.PHONY: help install setup-db download-data preprocess train start stop test clean docker-build docker-up docker-down

DATASET ?= nsl-kdd
MODELS  ?= random_forest xgboost
PORT    ?= 8000
DASH    ?= 8501

help:
	@echo ""
	@echo "  🛡️  NetGuard IDS — Available Commands"
	@echo ""
	@echo "  Setup:"
	@echo "    make install          Install Python dependencies"
	@echo "    make setup-db         Initialize PostgreSQL schema"
	@echo "    make download-data    Download NSL-KDD dataset"
	@echo ""
	@echo "  Training:"
	@echo "    make preprocess       Preprocess dataset (DATASET=nsl-kdd)"
	@echo "    make train            Train ML models (DATASET=nsl-kdd)"
	@echo "    make train-all        Train all models including deep learning"
	@echo ""
	@echo "  Run locally:"
	@echo "    make api              Start FastAPI backend (port 8000)"
	@echo "    make dashboard        Start Streamlit dashboard (port 8501)"
	@echo "    make capture          Start packet capture (requires root)"
	@echo ""
	@echo "  Docker:"
	@echo "    make docker-build     Build all Docker images"
	@echo "    make docker-up        Start all Docker services"
	@echo "    make docker-down      Stop all Docker services"
	@echo "    make docker-logs      Tail Docker logs"
	@echo ""
	@echo "  Testing:"
	@echo "    make test             Run all tests"
	@echo "    make test-unit        Run unit tests only"
	@echo "    make test-smoke       Run integration smoke tests"
	@echo "    make test-coverage    Run tests with coverage report"
	@echo ""
	@echo "  Misc:"
	@echo "    make lint             Run flake8 + mypy"
	@echo "    make format           Format code with black + isort"
	@echo "    make clean            Remove cached files"
	@echo ""

# ─────────────────────────────────────────────
# Setup
# ─────────────────────────────────────────────

install:
	pip install -r requirements-dev.txt
	@echo "✅ Dependencies installed"

setup-db:
	python scripts/setup_db.py
	@echo "✅ Database initialized"

download-data:
	python scripts/download_datasets.py --dataset $(DATASET)

# ─────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────

preprocess:
	python -m src.preprocessing.pipeline --dataset $(DATASET)
	@echo "✅ Preprocessing complete: data/processed/$(DATASET)/"

train:
	python scripts/train_models.py --dataset $(DATASET) --models $(MODELS)
	@echo "✅ Training complete: models/$(DATASET)/"

train-all:
	python scripts/train_models.py --dataset $(DATASET)
	@echo "✅ All models trained"

# ─────────────────────────────────────────────
# Run locally
# ─────────────────────────────────────────────

api:
	uvicorn src.api.main:app --host 0.0.0.0 --port $(PORT) --reload

dashboard:
	streamlit run src/dashboard/app.py --server.port $(DASH)

capture:
	sudo python src/capture/live_capture.py --interface eth0

# ─────────────────────────────────────────────
# Docker
# ─────────────────────────────────────────────

docker-build:
	docker compose build

docker-up:
	docker compose up -d
	@echo "✅ Services started"
	@echo "   Dashboard: http://localhost:$(DASH)"
	@echo "   API:       http://localhost:$(PORT)/docs"

docker-down:
	docker compose down

docker-logs:
	docker compose logs -f

docker-capture:
	docker compose --profile capture up -d

docker-production:
	docker compose --profile production up -d

docker-reset:
	@echo "⚠️  WARNING: This will delete all data!"
	docker compose down -v
	docker compose up -d

# ─────────────────────────────────────────────
# Testing
# ─────────────────────────────────────────────

test:
	pytest tests/ -v --tb=short

test-unit:
	pytest tests/unit/ -v

test-smoke:
	python tests/integration/test_smoke.py

test-integration:
	pytest tests/integration/ -v

test-coverage:
	pytest tests/ --cov=src --cov-report=html --cov-report=term-missing
	@echo "✅ Coverage report: htmlcov/index.html"

# ─────────────────────────────────────────────
# Code quality
# ─────────────────────────────────────────────

lint:
	flake8 src/ tests/ --max-line-length=100 --ignore=E501,W503
	mypy src/ --ignore-missing-imports --no-strict-optional

format:
	black src/ tests/ scripts/ --line-length 100
	isort src/ tests/ scripts/ --profile black

# ─────────────────────────────────────────────
# Maintenance
# ─────────────────────────────────────────────

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	find . -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	rm -rf htmlcov/ .coverage 2>/dev/null || true
	@echo "✅ Cleaned"

reload-model:
	curl -s -X POST http://localhost:$(PORT)/api/v1/models/reload | python -m json.tool

health:
	@curl -s http://localhost:$(PORT)/health | python -m json.tool
