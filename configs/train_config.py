"""
train_config.py

Training configuration for CodeAlchemist.

Used for:

1. Supervised Fine-Tuning (SFT)
2. Direct Preference Optimization (DPO)
3. Group Relative Policy Optimization (GRPO)
4. Dynamic Clip GRPO (DC-GRPO)
"""

from dataclasses import dataclass
import torch


@dataclass
class TrainConfig:

    # ======================================================
    # GENERAL
    # ======================================================

    RANDOM_SEED: int = 42

    DEVICE: str = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    # ======================================================
    # SFT
    # ======================================================

    NUM_EPOCHS: int = 2

    BATCH_SIZE: int = 1

    LEARNING_RATE: float = 1e-5

    WEIGHT_DECAY: float = 0.01

    WARMUP_RATIO: float = 0.03

    MAX_GRAD_NORM: float = 1.0

    # ======================================================
    # DATASET
    # ======================================================

    # APPS test dataset:
    # 5000 total directories
    # 3765 problems with solutions
    #
    # We use only those 3765.
    #
    # 90% = 3388 training
    # 10% = 377 held-out testing

    TOTAL_DATASET_SIZE: int = 3765

    SFT_TRAIN_SAMPLES: int = 3388

    TEST_SAMPLES: int = 377

    TRAIN_RATIO: float = 0.90

    TEST_RATIO: float = 0.10

    # ======================================================
    # SEQUENCE LENGTH
    # ======================================================

    MAX_INPUT_LENGTH: int = 1024

    MAX_OUTPUT_LENGTH: int = 768
    

    MAX_SEQUENCE_LENGTH: int = 1792
    # ======================================================
    # GENERATION
    # ======================================================

    TEMPERATURE: float = 0.8

    TOP_P: float = 0.95

    TOP_K: int = 50

    DO_SAMPLE: bool = True

    # ======================================================
    # GRPO
    # ======================================================

    # Diagnostic run uses 4 candidates.
    # Later, after everything works, this can be increased.

    #GROUP_SIZE: int = 5
    GROUP_SIZE: int = 4

    CLIP_EPSILON: float = 0.20

    KL_COEFFICIENT: float = 0.01

    # ------------------------------------------------------
    # IMPORTANT:
    # Only process ONE problem for the diagnostic run.
    #
    # DO NOT change this to 3388 yet.
    # ------------------------------------------------------

    #GRPO_MAX_PROBLEMS: int = 5
    GRPO_MAX_PROBLEMS = None

    # ------------------------------------------------------
    # Generation specifically for GRPO
    # ------------------------------------------------------

    GENERATION_MAX_LENGTH: int = 768
    

    GENERATION_TEMPERATURE: float = 0.8

    GENERATION_TOP_P: float = 0.95

    GENERATION_TOP_K: int = 50

    # ======================================================
    # GRPO OPTIMIZER
    # ======================================================

    GRPO_LEARNING_RATE: float = 1e-6

    GRPO_WEIGHT_DECAY: float = 0.01

    GRPO_MAX_GRAD_NORM: float = 5.0

    # ======================================================
    # DC-GRPO
    # ======================================================

    GAMMA: float = 1.8

    LAMBDA: float = 0.15


    # GRPO checkpointing and resume
    GRPO_CHECKPOINT_INTERVAL = 75
    GRPO_RESUME = True

    # ======================================================
    # EVALUATION
    # ======================================================

    PASS_AT_K: tuple = (1, 5)

    EFF_AT_K: tuple = (1, 5)

    # Keep this consistent with GROUP_SIZE.
    NUM_GENERATIONS: int = 4

    # ======================================================
    # CHECKPOINTING / LOGGING
    # ======================================================

    SAVE_EVERY: int = 500

    EVAL_EVERY: int = 500

    LOG_EVERY: int = 50

    # ======================================================
    # MIXED PRECISION
    # ======================================================

    USE_FP16: bool = False

    USE_BF16: bool = False

    # ======================================================
    # MULTI-GPU
    # ======================================================

    DISTRIBUTED: bool = False

    NUM_WORKERS: int = 4


TRAIN_CONFIG = TrainConfig()