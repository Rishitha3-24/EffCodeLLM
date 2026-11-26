"""
model_config.py

Configuration file for all supported foundation models in CodeAlchemist.

Supported Models:
    - Qwen2.5-Coder
    - DeepSeek-Coder
    - Llama 3.2
"""

from dataclasses import dataclass, field
from typing import Dict, Any, List

import torch


# ==========================================================
# SUPPORTED FOUNDATION MODELS
# ==========================================================

SUPPORTED_MODELS: Dict[str, Dict[str, Any]] = {
    "qwen": {
        "hf_id": "Qwen/Qwen2.5-Coder-1.5B",
        "padding_side": "left",
        "trust_remote_code": True,
    },
    "deepseek": {
        "hf_id": "deepseek-ai/deepseek-coder-1.3b-base",
        "padding_side": "left",
        "trust_remote_code": True,
    },
    "llama": {
        "hf_id": "meta-llama/Llama-3.2-1B",
        "padding_side": "right",
        "trust_remote_code": False,
    },
}


# ==========================================================
# MODEL CONFIGURATION
# ==========================================================

@dataclass
class ModelConfig:

    # ------------------------------------------------------
    # MODEL
    # ------------------------------------------------------

    MODEL_NAME: str = "qwen"

    DEVICE: str = field(
        default_factory=lambda: (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    )

    DTYPE: torch.dtype = field(
        default_factory=lambda: (
            torch.float16 if torch.cuda.is_available()
            else torch.float32
        )
    )

    LOAD_IN_4BIT: bool = False
    LOAD_IN_8BIT: bool = False

    # ------------------------------------------------------
    # SEQUENCE LENGTHS
    # ------------------------------------------------------

    # Maximum problem prompt length during SFT/inference.
    MAX_INPUT_LENGTH: int = 2048

    # Maximum reference solution length during SFT.
    MAX_OUTPUT_LENGTH: int = 768

    # Maximum combined prompt + solution length.
    MAX_SEQUENCE_LENGTH: int = 2816

    # Maximum tokens generated during inference.
    MAX_GENERATION_LENGTH: int = 768

    # ------------------------------------------------------
    # GENERATION
    # ------------------------------------------------------

    TEMPERATURE: float = 0.8
    TOP_P: float = 0.95
    TOP_K: int = 50
    DO_SAMPLE: bool = True

    NUM_RETURN_SEQUENCES: int = 4

    # ------------------------------------------------------
    # LoRA
    # ------------------------------------------------------

    USE_LORA: bool = True

    LORA_R: int = 16
    LORA_ALPHA: int = 32
    LORA_DROPOUT: float = 0.05

    TARGET_MODULES: List[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
        ]
    )

    # ------------------------------------------------------
    # CHECKPOINT PATHS
    # ------------------------------------------------------

    SFT_CHECKPOINT: str = "checkpoints/sft/epoch_2"

    GRPO_CHECKPOINT: str = "checkpoints/grpo/final"

    # ------------------------------------------------------
    # MODEL PROPERTIES
    # ------------------------------------------------------

    @property
    def MODEL_ID(self) -> str:
        return SUPPORTED_MODELS[self.MODEL_NAME]["hf_id"]

    @property
    def PADDING_SIDE(self) -> str:
        return SUPPORTED_MODELS[self.MODEL_NAME]["padding_side"]

    @property
    def TRUST_REMOTE_CODE(self) -> bool:
        return SUPPORTED_MODELS[self.MODEL_NAME]["trust_remote_code"]

    # ------------------------------------------------------
    # VALIDATION
    # ------------------------------------------------------

    def validate(self) -> None:

        if self.MODEL_NAME not in SUPPORTED_MODELS:
            raise ValueError(
                f"Unsupported model: {self.MODEL_NAME}. "
                f"Choose from {list(SUPPORTED_MODELS.keys())}."
            )

        if self.LOAD_IN_4BIT and self.LOAD_IN_8BIT:
            raise ValueError(
                "LOAD_IN_4BIT and LOAD_IN_8BIT cannot both be True."
            )

        if self.MAX_INPUT_LENGTH <= 0:
            raise ValueError("MAX_INPUT_LENGTH must be positive.")

        if self.MAX_OUTPUT_LENGTH <= 0:
            raise ValueError("MAX_OUTPUT_LENGTH must be positive.")

        if self.MAX_SEQUENCE_LENGTH < (
            self.MAX_INPUT_LENGTH + self.MAX_OUTPUT_LENGTH
        ):
            raise ValueError(
                "MAX_SEQUENCE_LENGTH must be at least "
                "MAX_INPUT_LENGTH + MAX_OUTPUT_LENGTH."
            )

        if self.MAX_GENERATION_LENGTH <= 0:
            raise ValueError(
                "MAX_GENERATION_LENGTH must be positive."
            )

        if not 0.0 < self.TOP_P <= 1.0:
            raise ValueError("TOP_P must be in the interval (0, 1].")

        if self.TEMPERATURE <= 0:
            raise ValueError("TEMPERATURE must be positive.")

        if self.LORA_R <= 0:
            raise ValueError("LORA_R must be positive.")

        if self.LORA_ALPHA <= 0:
            raise ValueError("LORA_ALPHA must be positive.")


# ==========================================================
# GLOBAL CONFIGURATION
# ==========================================================

MODEL_CONFIG = ModelConfig()
MODEL_CONFIG.validate()