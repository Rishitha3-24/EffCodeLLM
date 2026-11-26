"""
paths.py

Centralized file and folder paths for CodeAlchemist.
"""

from pathlib import Path


# ======================================================
# Root Directory
# ======================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ======================================================
# Dataset Paths
# ======================================================

DATASET_DIR = PROJECT_ROOT / "datasets"

APPS_DATASET_DIR = DATASET_DIR / "apps"

PROCESSED_DATASET_DIR = (
    PROJECT_ROOT / "data_pipeline" / "processed"
)

TRAIN_DATASET = (
    PROCESSED_DATASET_DIR / "train_final.json"
)

TEST_DATASET = (
    PROCESSED_DATASET_DIR / "test.json"
)


# ======================================================
# Model Paths
# ======================================================

MODEL_DIR = PROJECT_ROOT / "models"

CHECKPOINT_DIR = (
    PROJECT_ROOT / "checkpoints"
)


# ======================================================
# Output Paths
# ======================================================

OUTPUT_DIR = (
    PROJECT_ROOT / "outputs"
)

GENERATED_CODE_DIR = (
    OUTPUT_DIR / "generated_code"
)

METRICS_DIR = (
    OUTPUT_DIR / "metrics"
)

PREDICTIONS_DIR = (
    OUTPUT_DIR / "predictions"
)


# ======================================================
# Logging
# ======================================================

LOG_DIR = (
    PROJECT_ROOT / "logs"
)


# ======================================================
# Documentation
# ======================================================

DOCS_DIR = (
    PROJECT_ROOT / "docs"
)


# ======================================================
# Notebooks
# ======================================================

NOTEBOOK_DIR = (
    PROJECT_ROOT / "notebooks"
)