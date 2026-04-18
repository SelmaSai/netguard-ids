-- NetGuard IDS — PostgreSQL Schema

CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- ── Alerts table ─────────────────────────────────────────
CREATE TABLE IF NOT EXISTS alerts (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    timestamp       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    attack_type     VARCHAR(50) NOT NULL,
    confidence      FLOAT NOT NULL,
    severity        VARCHAR(20) NOT NULL,
    src_ip          INET,
    dst_ip          INET,
    src_port        INTEGER,
    dst_port        INTEGER,
    protocol        VARCHAR(10),
    duration        FLOAT,
    src_bytes       BIGINT,
    dst_bytes       BIGINT,
    model_used      VARCHAR(50),
    raw_scores      JSONB,
    acknowledged    BOOLEAN DEFAULT FALSE,
    notes           TEXT,
    created_at      TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_alerts_timestamp ON alerts(timestamp DESC);
CREATE INDEX idx_alerts_attack_type ON alerts(attack_type);
CREATE INDEX idx_alerts_severity ON alerts(severity);
CREATE INDEX idx_alerts_src_ip ON alerts(src_ip);

-- ── Detections table (all traffic, not just alerts) ──────
CREATE TABLE IF NOT EXISTS detections (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    timestamp       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    attack_type     VARCHAR(50) NOT NULL,
    confidence      FLOAT NOT NULL,
    is_attack       BOOLEAN NOT NULL,
    src_ip          INET,
    dst_ip          INET,
    protocol        VARCHAR(10),
    features        JSONB
);

CREATE INDEX idx_detections_timestamp ON detections(timestamp DESC);
CREATE INDEX idx_detections_is_attack ON detections(is_attack);

-- ── Models registry ───────────────────────────────────────
CREATE TABLE IF NOT EXISTS models (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    name            VARCHAR(100) NOT NULL,
    version         VARCHAR(50) NOT NULL,
    algorithm       VARCHAR(50) NOT NULL,
    dataset         VARCHAR(50),
    accuracy        FLOAT,
    f1_score        FLOAT,
    is_active       BOOLEAN DEFAULT FALSE,
    model_path      TEXT,
    training_date   TIMESTAMPTZ,
    metadata        JSONB,
    created_at      TIMESTAMPTZ DEFAULT NOW()
);

-- ── System metrics ────────────────────────────────────────
CREATE TABLE IF NOT EXISTS system_metrics (
    id              SERIAL PRIMARY KEY,
    timestamp       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    packets_total   BIGINT DEFAULT 0,
    alerts_total    BIGINT DEFAULT 0,
    attacks_per_min FLOAT DEFAULT 0,
    cpu_percent     FLOAT,
    memory_mb       FLOAT,
    inference_ms    FLOAT
);

CREATE INDEX idx_metrics_timestamp ON system_metrics(timestamp DESC);

-- ── Seed: default model entry ─────────────────────────────
INSERT INTO models (name, version, algorithm, is_active)
VALUES ('ensemble_v1', '1.0.0', 'VotingEnsemble', true)
ON CONFLICT DO NOTHING;
