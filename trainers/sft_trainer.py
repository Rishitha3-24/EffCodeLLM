"""
sft_trainer.py

Supervised Fine-Tuning trainer for CodeAlchemist.

Uses:
    - Qwen2.5-Coder-1.5B
    - LoRA
    - FP16 mixed precision
    - Gradient checkpointing

Dataset:
    4623 training samples

Testing:
    377 samples
    Used separately for final evaluation

No validation split is used during SFT.
"""

from pathlib import Path

import torch

from torch.optim import AdamW

from transformers import (
    get_linear_schedule_with_warmup
)

from tqdm import tqdm

from models.policy_model import PolicyModel

from data_pipeline.dataloader import (
    DataLoaderFactory
)

from configs.paths import TRAIN_DATASET

from configs.train_config import (
    TRAIN_CONFIG
)


class SFTTrainer:

    def __init__(self):

        # ==================================================
        # DEVICE
        # ==================================================

        self.device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        print(
            f"Using device: {self.device}"
        )

        if self.device.type == "cuda":

            print(
                f"GPU: "
                f"{torch.cuda.get_device_name(0)}"
            )

            print(
                f"GPU Memory: "
                f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB"
            )


        # ==================================================
        # MODEL
        # ==================================================

        policy = PolicyModel()

        self.model = policy.get_model()

        self.tokenizer = policy.get_tokenizer()


        # ==================================================
        # GRADIENT CHECKPOINTING
        # ==================================================

        if hasattr(
            self.model,
            "gradient_checkpointing_enable"
        ):

            self.model.gradient_checkpointing_enable()

            print(
                "Gradient checkpointing: ENABLED"
            )


        if hasattr(
            self.model,
            "enable_input_require_grads"
        ):

            self.model.enable_input_require_grads()


        # ==================================================
        # DISABLE CACHE DURING TRAINING
        # ==================================================

        if hasattr(
            self.model,
            "config"
        ):

            self.model.config.use_cache = False


        # ==================================================
        # MOVE MODEL
        # ==================================================

        self.model.to(self.device)


        # ==================================================
        # FP16
        # ==================================================

        self.use_amp = (
            self.device.type == "cuda"
            and TRAIN_CONFIG.USE_FP16
        )

        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=self.use_amp
        )

        print(
            f"Mixed precision FP16: "
            f"{'ENABLED' if self.use_amp else 'DISABLED'}"
        )


        # ==================================================
        # DATA
        # ==================================================

        loader_factory = DataLoaderFactory()

        # --------------------------------------------------
        # IMPORTANT:
        # SFT uses TRAIN_DATASET only.
        #
        # TRAIN_DATASET = train.json
        # TRAIN_DATASET contains the SFT training samples.
        #
        # TEST_DATASET = test.json
        # TEST_DATASET contains 377 samples.
        #
        # TEST_DATASET must NOT be used during SFT.
        # --------------------------------------------------

        self.train_loader = (
            loader_factory.create_train_loader(
                TRAIN_DATASET
            )
        )


        print(
            "\nDATASET"
        )

        print(
            f"SFT training samples: "
            f"{len(self.train_loader.dataset)}"
        )


        # ==================================================
        # OPTIMIZER
        # ==================================================

        trainable_parameters = [

            p

            for p in self.model.parameters()

            if p.requires_grad

        ]

        trainable_count = sum(
            p.numel()
            for p in trainable_parameters
        )

        print(
            f"Trainable parameters: "
            f"{trainable_count:,}"
        )


        self.optimizer = AdamW(

            trainable_parameters,

            lr=TRAIN_CONFIG.LEARNING_RATE,

            weight_decay=TRAIN_CONFIG.WEIGHT_DECAY

        )


        # ==================================================
        # SCHEDULER
        # ==================================================

        total_steps = (

            len(self.train_loader)

            * TRAIN_CONFIG.NUM_EPOCHS

        )

        warmup_steps = int(

            TRAIN_CONFIG.WARMUP_RATIO

            * total_steps

        )

        print(
            f"Total training steps: "
            f"{total_steps}"
        )

        print(
            f"Warmup steps: "
            f"{warmup_steps}"
        )


        self.scheduler = (
            get_linear_schedule_with_warmup(

                self.optimizer,

                num_warmup_steps=warmup_steps,

                num_training_steps=total_steps

            )
        )


    # ======================================================
    # TRAIN ONE EPOCH
    # ======================================================

    def train_one_epoch(self):

        self.model.train()

        total_loss = 0.0

        progress = tqdm(

            self.train_loader,

            desc="Training"

        )


        for batch_idx, batch in enumerate(
            progress
        ):

            input_ids = batch[
                "input_ids"
            ].to(
                self.device,
                non_blocking=True
            )

            attention_mask = batch[
                "attention_mask"
            ].to(
                self.device,
                non_blocking=True
            )

            labels = batch[
                "labels"
            ].to(
                self.device,
                non_blocking=True
            )


            self.optimizer.zero_grad(
                set_to_none=True
            )


            # --------------------------------------------------
            # Forward
            # --------------------------------------------------

            with torch.autocast(

                device_type="cuda",

                dtype=torch.float16,

                enabled=self.use_amp

            ):

                outputs = self.model(

                    input_ids=input_ids,

                    attention_mask=attention_mask,

                    labels=labels

                )

                loss = outputs.loss


            # --------------------------------------------------
            # NaN / Inf check
            # --------------------------------------------------

            if not torch.isfinite(loss):

                print(
                    f"\nERROR: Non-finite loss "
                    f"at batch {batch_idx}"
                )

                print(
                    f"Loss: {loss}"
                )

                raise RuntimeError(
                    "Training stopped because "
                    "loss became NaN/Inf."
                )


            # --------------------------------------------------
            # Backward
            # --------------------------------------------------

            self.scaler.scale(
                loss
            ).backward()


            # --------------------------------------------------
            # Unscale gradients
            # --------------------------------------------------

            self.scaler.unscale_(
                self.optimizer
            )


            # --------------------------------------------------
            # Gradient clipping
            # --------------------------------------------------

            torch.nn.utils.clip_grad_norm_(

                self.model.parameters(),

                max_norm=TRAIN_CONFIG.MAX_GRAD_NORM

            )


            # --------------------------------------------------
            # Optimizer
            # --------------------------------------------------

            self.scaler.step(
                self.optimizer
            )

            self.scaler.update()


            # --------------------------------------------------
            # Scheduler
            # --------------------------------------------------

            self.scheduler.step()


            # --------------------------------------------------
            # Logging
            # --------------------------------------------------

            loss_value = loss.item()

            total_loss += loss_value

            progress.set_postfix(
                loss=f"{loss_value:.4f}"
            )


            # --------------------------------------------------
            # Cleanup
            # --------------------------------------------------

            del input_ids
            del attention_mask
            del labels
            del outputs
            del loss


            if (
                self.device.type == "cuda"
                and batch_idx % 50 == 0
            ):

                torch.cuda.empty_cache()


        return (
            total_loss
            / len(self.train_loader)
        )


    # ======================================================
    # TRAIN
    # ======================================================

    def train(self):

        print("=" * 60)

        print(
            "Starting Supervised Fine-Tuning"
        )

        print("=" * 60)

        print(
            f"Epochs: "
            f"{TRAIN_CONFIG.NUM_EPOCHS}"
        )

        print(
            f"Batch size: "
            f"{TRAIN_CONFIG.BATCH_SIZE}"
        )

        print(
            f"SFT training samples: "
            f"{len(self.train_loader.dataset)}"
        )

        print(
            "Validation: DISABLED"
        )

        print(
            "Test set: 377 samples "
            "(used separately for final evaluation)"
        )

        print("=" * 60)


        for epoch in range(
            TRAIN_CONFIG.NUM_EPOCHS
        ):

            epoch_number = epoch + 1

            print(
                f"\nEpoch "
                f"{epoch_number}/"
                f"{TRAIN_CONFIG.NUM_EPOCHS}"
            )


            # --------------------------------------------------
            # Training
            # --------------------------------------------------

            train_loss = (
                self.train_one_epoch()
            )


            print(
                f"Epoch {epoch_number} "
                f"Training Loss: "
                f"{train_loss:.4f}"
            )


            # --------------------------------------------------
            # GPU memory
            # --------------------------------------------------

            if self.device.type == "cuda":

                allocated = (

                    torch.cuda.memory_allocated()

                    / 1024**3

                )

                reserved = (

                    torch.cuda.memory_reserved()

                    / 1024**3

                )

                print(

                    f"GPU Memory - "

                    f"Allocated: "
                    f"{allocated:.2f} GB | "

                    f"Reserved: "
                    f"{reserved:.2f} GB"

                )


            # --------------------------------------------------
            # Save checkpoint for this epoch
            # --------------------------------------------------

            self.save_checkpoint(
                epoch_number
            )


        print(
            "\nSFT training complete."
        )


    # ======================================================
    # SAVE CHECKPOINT
    # ======================================================

    def save_checkpoint(
        self,
        epoch_number: int
    ):

        # --------------------------------------------------
        # Epoch-specific checkpoint
        # --------------------------------------------------

        epoch_path = Path(
            f"checkpoints/sft/epoch_{epoch_number}"
        )

        epoch_path.mkdir(
            parents=True,
            exist_ok=True
        )


        self.model.save_pretrained(
            epoch_path
        )

        self.tokenizer.save_pretrained(
            epoch_path
        )


        print(
            f"\nEpoch {epoch_number} "
            f"checkpoint saved to "
            f"{epoch_path}"
        )


        # --------------------------------------------------
        # Update main SFT checkpoint
        #
        # inference.py loads:
        #
        # checkpoints/sft
        #
        # Therefore this remains the latest checkpoint.
        # --------------------------------------------------

        final_path = Path(
            "checkpoints/sft"
        )

        self.model.save_pretrained(
            final_path
        )

        self.tokenizer.save_pretrained(
            final_path
        )


        print(
            f"Current SFT checkpoint "
            f"updated at "
            f"{final_path}"
        )


# ==========================================================
# MAIN
# ==========================================================

if __name__ == "__main__":

    trainer = SFTTrainer()

    trainer.train()