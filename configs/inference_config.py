"""
inference_config.py

Inference configuration.
"""

from dataclasses import dataclass


@dataclass
class InferenceConfig:

    MAX_NEW_TOKENS = 512

    TEMPERATURE = 0.8

    TOP_P = 0.95

    TOP_K = 50

    NUM_RETURN_SEQUENCES = 5

    DO_SAMPLE = True

    REPETITION_PENALTY = 1.05

    EARLY_STOPPING = True


INFERENCE_CONFIG = InferenceConfig()