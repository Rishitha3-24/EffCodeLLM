"""
reward_config.py

Reward configuration for CodeAlchemist.

This file defines all reward-related hyperparameters
used by GRPO and DC-GRPO.

Paper:

Compilation Reward
Correctness Reward
Efficiency Reward

↓

Fused Reward
"""

from dataclasses import dataclass


@dataclass
class RewardConfig:

    # ======================================================
    # Compilation Reward
    # ======================================================

    ENABLE_COMPILATION_REWARD = True

    COMPILATION_SUCCESS_REWARD = 1.0

    COMPILATION_FAILURE_REWARD = 0.0

    # ======================================================
    # Correctness Reward
    # ======================================================

    ENABLE_CORRECTNESS_REWARD = True

    CORRECTNESS_MIN = 0.0

    CORRECTNESS_MAX = 1.0

    # ======================================================
    # Efficiency Reward
    # ======================================================

    ENABLE_EFFICIENCY_REWARD = True

    EFFICIENCY_MIN = 0.0

    EFFICIENCY_MAX = 1.0

    # ======================================================
    # Fused Reward Weights
    # ======================================================

    COMPILATION_WEIGHT = 0.5
    CORRECTNESS_WEIGHT = 1.0
    EFFICIENCY_WEIGHT = 1.5

    # ======================================================
    # Runtime Evaluation
    # ======================================================

    EXECUTION_TIMEOUT = 10

    NORMALIZE_EFFICIENCY = True

    REPLACE_INFINITY = True

    # ======================================================
    # Reward Normalization
    # ======================================================

    STANDARDIZE_REWARD = True

    EPSILON = 1e-8


REWARD_CONFIG = RewardConfig()