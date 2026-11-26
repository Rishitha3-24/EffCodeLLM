"""
dataloader.py

PyTorch Dataset and DataLoader for CodeAlchemist.

Dataset pipeline:

Train Dataset
↓
Prompt Builder
↓
Tokenizer
↓
PyTorch Dataset
↓
DataLoader

Dataset:
    4623 SFT training samples

Test dataset:
    377 samples
    Used separately for final evaluation
"""

from __future__ import annotations

import json
from pathlib import Path

from torch.utils.data import Dataset, DataLoader

from data_pipeline.prompt_builder import PromptBuilder
from data_pipeline.tokenizer import CodeTokenizer

from configs.train_config import TRAIN_CONFIG


# ==========================================================
# SFT Dataset
# ==========================================================

class APPSDataset(Dataset):
    """
    PyTorch Dataset for Supervised Fine-Tuning.

    Loads the complete training dataset.

    Training:
        train.json
        4623 samples
    """

    def __init__(
        self,
        json_file: str,
        start_idx: int = 0,
        limit: int | None = None
    ):

        self.json_file = Path(json_file)

        # --------------------------------------------------
        # Load dataset
        # --------------------------------------------------

        with open(
            self.json_file,
            "r",
            encoding="utf-8"
        ) as f:

            all_samples = json.load(f)

        total_samples = len(all_samples)

        # --------------------------------------------------
        # Select required portion
        # --------------------------------------------------

        if limit is None:

            self.samples = all_samples[start_idx:]

        else:

            end_idx = start_idx + limit

            self.samples = all_samples[
                start_idx:end_idx
            ]

        print(
            f"Dataset file: {self.json_file}"
        )

        print(
            f"Total samples available: "
            f"{total_samples}"
        )

        print(
            f"Selected samples: "
            f"{len(self.samples)}"
        )

        if len(self.samples) > 0:

            print(
                f"Index range: "
                f"{start_idx} - "
                f"{start_idx + len(self.samples) - 1}"
            )

        # --------------------------------------------------
        # Prompt builder
        # --------------------------------------------------

        self.prompt_builder = PromptBuilder()

        # --------------------------------------------------
        # Tokenizer
        # --------------------------------------------------

        self.tokenizer = CodeTokenizer()


    # ======================================================
    # Length
    # ======================================================

    def __len__(self):

        return len(self.samples)


    # ======================================================
    # Get sample
    # ======================================================

    def __getitem__(self, idx):

        sample = self.samples[idx]

        # --------------------------------------------------
        # Build training prompt
        # --------------------------------------------------

        training_sample = (
            self.prompt_builder.build_training_sample(
                sample
            )
        )

        # --------------------------------------------------
        # Encode prompt + response
        # --------------------------------------------------

        encoded = (
            self.tokenizer.encode_training_sample(
                training_sample["prompt"],
                training_sample["response"]
            )
        )

        return {

            "input_ids":
                encoded["input_ids"].squeeze(0),

            "attention_mask":
                encoded["attention_mask"].squeeze(0),

            "labels":
                encoded["labels"].squeeze(0)

        }


# ==========================================================
# DataLoader Factory
# ==========================================================

class DataLoaderFactory:

    def create_train_loader(
        self,
        dataset_json: str
    ):

        dataset = APPSDataset(
            dataset_json,
            start_idx=0,
            limit=TRAIN_CONFIG.SFT_TRAIN_SAMPLES
        )

        print(
            "\nSFT TRAINING DATA"
        )

        print(
            f"Samples: {len(dataset)}"
        )

        print(
            f"Batch size: "
            f"{TRAIN_CONFIG.BATCH_SIZE}"
        )

        return DataLoader(
            dataset,
            batch_size=TRAIN_CONFIG.BATCH_SIZE,
            shuffle=True,
            num_workers=TRAIN_CONFIG.NUM_WORKERS,
            pin_memory=True
        )