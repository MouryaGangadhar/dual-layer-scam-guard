-- Initialize databases for Dual-Layer Scam & Drift Guard and MLflow tracking
CREATE DATABASE mlflow_db;
GRANT ALL PRIVILEGES ON DATABASE mlflow_db TO scamguard;
