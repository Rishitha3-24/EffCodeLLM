"""
tokenizer.py

Tokenization utilities for CodeAlchemist.

Supports:
    - Qwen2.5-Coder
    - DeepSeek-Coder
    - Llama 3.x

For SFT:
    - Prompt tokens are masked with -100.
    - Response tokens contribute to the training loss.
    - Prompt and response have separate token budgets.
    - EOS is appended to the response when available.
    - Padding tokens are excluded from the loss.
    - Prompt truncation cannot silently remove the response.

Author: CodeAlchemist
"""

from __future__ import annotations

from typing import Dict, List

import torch
from transformers import AutoTokenizer

from configs.model_config import MODEL_CONFIG


class CodeTokenizer:
    """
    Tokenization utilities for causal language models.
    """

    def __init__(self):

        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_CONFIG.MODEL_ID,
            trust_remote_code=MODEL_CONFIG.TRUST_REMOTE_CODE
        )

        # --------------------------------------------------
        # Configure padding token
        # --------------------------------------------------

        if self.tokenizer.pad_token_id is None:

            if self.tokenizer.eos_token is not None:
                self.tokenizer.pad_token = (
                    self.tokenizer.eos_token
                )
            else:
                raise ValueError(
                    "Tokenizer has neither a padding token "
                    "nor an EOS token."
                )

        # --------------------------------------------------
        # Padding side
        # --------------------------------------------------

        self.tokenizer.padding_side = (
            MODEL_CONFIG.PADDING_SIDE
        )

        # --------------------------------------------------
        # Token budgets
        # --------------------------------------------------

        self.max_input_length = int(
            MODEL_CONFIG.MAX_INPUT_LENGTH
        )

        self.max_output_length = int(
            MODEL_CONFIG.MAX_OUTPUT_LENGTH
        )

        self.max_sequence_length = int(
            getattr(
                MODEL_CONFIG,
                "MAX_SEQUENCE_LENGTH",
                self.max_input_length + self.max_output_length
            )
        )

        if self.max_input_length <= 0:
            raise ValueError(
                "MAX_INPUT_LENGTH must be positive."
            )

        if self.max_output_length <= 0:
            raise ValueError(
                "MAX_OUTPUT_LENGTH must be positive."
            )

        if self.max_sequence_length < (
            self.max_input_length + self.max_output_length
        ):
            raise ValueError(
                "MAX_SEQUENCE_LENGTH must be at least "
                "MAX_INPUT_LENGTH + MAX_OUTPUT_LENGTH."
            )

    # ======================================================
    # Internal tokenization helpers
    # ======================================================

    def _encode_prompt(
        self,
        prompt: str
    ) -> List[int]:
        """
        Encode the prompt and enforce its token budget.

        The prompt builder is expected to provide the intended
        prompt format, including any required chat-template
        markers.
        """

        prompt_ids = self.tokenizer.encode(
            prompt,
            add_special_tokens=False
        )

        # Preserve the beginning of the prompt, where the
        # problem statement and initial instructions normally
        # appear.
        if len(prompt_ids) > self.max_input_length:

            prompt_ids = prompt_ids[
                :self.max_input_length
            ]

        return prompt_ids

    def _encode_response(
        self,
        response: str
    ) -> List[int]:
        """
        Encode the reference solution and append EOS when
        available.

        Reserve one token position for EOS so that the response
        never exceeds MAX_OUTPUT_LENGTH.
        """

        response_ids = self.tokenizer.encode(
            response,
            add_special_tokens=False
        )

        eos_token_id = self.tokenizer.eos_token_id

        if eos_token_id is not None:

            response_ids = response_ids[
                :self.max_output_length - 1
            ]

            response_ids.append(
                eos_token_id
            )

        else:

            response_ids = response_ids[
                :self.max_output_length
            ]

        return response_ids

    # ======================================================
    # Encode prompt only
    # ======================================================

    def encode_prompt(
        self,
        prompt: str
    ) -> Dict[str, torch.Tensor]:
        """
        Encode a prompt for inference.

        Returns:
            input_ids
            attention_mask
        """

        encoded = self.tokenizer(
            prompt,
            max_length=self.max_input_length,
            truncation=True,
            padding="max_length",
            add_special_tokens=False,
            return_tensors="pt"
        )

        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"]
        }

    # ======================================================
    # Encode prompt + response for SFT
    # ======================================================

    def encode_training_sample(
        self,
        prompt: str,
        response: str
    ) -> Dict[str, torch.Tensor]:
        """
        Encode one supervised fine-tuning example.

        Sequence:
            [PROMPT TOKENS][RESPONSE TOKENS][PADDING]

        Labels:
            [-100 ... -100][RESPONSE TOKEN IDS][-100 ...]

        Prompt and padding positions are excluded from the loss.
        Only reference-solution tokens contribute to the loss.
        """

        # --------------------------------------------------
        # Encode prompt and response independently
        # --------------------------------------------------

        prompt_ids = self._encode_prompt(prompt)

        response_ids = self._encode_response(response)

        if not prompt_ids:
            raise ValueError(
                "The encoded prompt is empty."
            )

        if not response_ids:
            raise ValueError(
                "The encoded response is empty."
            )

        # --------------------------------------------------
        # Combine the two sequences
        # --------------------------------------------------

        input_ids_list = (
            prompt_ids + response_ids
        )

        # The separate token budgets guarantee that the
        # combined sequence fits within MAX_SEQUENCE_LENGTH.
        if len(input_ids_list) > self.max_sequence_length:
            raise ValueError(
                "Combined sequence exceeds MAX_SEQUENCE_LENGTH. "
                "Check model_config.py."
            )

        prompt_length = len(prompt_ids)

        # --------------------------------------------------
        # Build labels
        # --------------------------------------------------

        # Ignore prompt tokens when calculating the loss.
        labels_list = (
            [-100] * prompt_length
            + response_ids
        )

        # --------------------------------------------------
        # Build attention mask
        # --------------------------------------------------

        # All actual tokens are attended to.
        attention_mask_list = (
            [1] * len(input_ids_list)
        )

        # --------------------------------------------------
        # Pad to a fixed sequence length
        # --------------------------------------------------

        pad_length = (
            self.max_sequence_length
            - len(input_ids_list)
        )

        pad_token_id = self.tokenizer.pad_token_id

        if pad_length > 0:

            input_ids_list.extend(
                [pad_token_id] * pad_length
            )

            labels_list.extend(
                [-100] * pad_length
            )

            attention_mask_list.extend(
                [0] * pad_length
            )

        # --------------------------------------------------
        # Convert to tensors
        # --------------------------------------------------

        input_ids = torch.tensor(
            input_ids_list,
            dtype=torch.long
        )

        labels = torch.tensor(
            labels_list,
            dtype=torch.long
        )

        attention_mask = torch.tensor(
            attention_mask_list,
            dtype=torch.long
        )

        # --------------------------------------------------
        # Validate the encoded example
        # --------------------------------------------------

        assert input_ids.numel() == self.max_sequence_length

        assert labels.numel() == self.max_sequence_length

        assert (
            attention_mask.numel()
            == self.max_sequence_length
        )

        assert (
            (labels[:prompt_length] == -100).all().item()
        )

        assert (
            (labels[prompt_length:prompt_length + len(response_ids)]
             != -100).all().item()
        )

        assert (
            (labels[attention_mask == 0] == -100).all().item()
        )

        return {
            "input_ids": input_ids.unsqueeze(0),
            "attention_mask": attention_mask.unsqueeze(0),
            "labels": labels.unsqueeze(0)
        }

    # ======================================================
    # Batch encoding
    # ======================================================

    def encode_batch(
        self,
        prompts
    ) -> Dict[str, torch.Tensor]:
        """
        Encode multiple prompts for inference.
        """

        return self.tokenizer(
            prompts,
            max_length=self.max_input_length,
            truncation=True,
            padding=True,
            add_special_tokens=False,
            return_tensors="pt"
        )

    # ======================================================
    # Token statistics
    # ======================================================

    def token_count(
        self,
        text: str
    ) -> int:
        """
        Return the number of tokens in a text string.
        """

        return len(
            self.tokenizer.encode(
                text,
                add_special_tokens=False
            )
        )