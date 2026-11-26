"""
grpo_inference.py

Inference pipeline for the GRPO CodeAlchemist model.

Loads:
    - Base Qwen2.5-Coder model
    - Trained SFT LoRA adapter from checkpoints/sft
    - Trained GRPO LoRA adapter from checkpoints/grpo/final

Evaluates:
    - 377 held-out test problems

Important:
    Reference solutions are NEVER given to the model.

Output:
    outputs/predictions/grpo_predictions.json
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from tqdm import tqdm
from peft import PeftModel

from configs.model_config import MODEL_CONFIG
from models.base.model_factory import ModelFactory
from data_pipeline.prompt_builder import PromptBuilder


# ==========================================================
# Paths
# ==========================================================

TEST_DATASET = Path(
    "data_pipeline/processed/test.json"
)

SFT_CHECKPOINT = Path(
    "checkpoints/sft"
)

GRPO_CHECKPOINT = Path(
    "checkpoints/grpo/final"
)

OUTPUT_DIR = Path(
    "outputs/predictions"
)

OUTPUT_FILE = (
    OUTPUT_DIR / "grpo_predictions.json"
)


# ==========================================================
# Generation Configuration
# ==========================================================
#
# IMPORTANT:
# Keep these the SAME as inference.py.
#
# This makes the SFT vs GRPO comparison fair.
# Both models use deterministic decoding.
# ==========================================================

MAX_NEW_TOKENS = (
    MODEL_CONFIG.MAX_GENERATION_LENGTH
)

TEMPERATURE = 0.0

TOP_P = 1.0

DO_SAMPLE = False


# ==========================================================
# Inference
# ==========================================================

class GRPOInference:

    def __init__(self):

        # --------------------------------------------------
        # Device
        # --------------------------------------------------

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
                f"{torch.cuda.get_device_properties(0).total_memory / (1024 ** 3):.2f} GB"
            )


        # --------------------------------------------------
        # Load BASE MODEL
        # --------------------------------------------------

        print(
            "\nLoading base model..."
        )

        self.model, self.tokenizer = (
            ModelFactory.load()
        )


        # --------------------------------------------------
        # Load SFT LoRA adapter
        # --------------------------------------------------
        #
        # The GRPO checkpoint was trained on top of
        # the SFT model.
        #
        # Therefore:
        #
        # Base model
        #      ↓
        # SFT adapter
        #      ↓
        # GRPO adapter
        #
        # We must load the SFT adapter first.
        # --------------------------------------------------

        print(
            "\nLoading SFT adapter..."
        )

        if not SFT_CHECKPOINT.exists():

            raise FileNotFoundError(
                f"SFT checkpoint not found: "
                f"{SFT_CHECKPOINT}"
            )


        self.model = PeftModel.from_pretrained(

            self.model,

            str(SFT_CHECKPOINT),

            is_trainable=False

        )


        # --------------------------------------------------
        # Load GRPO adapter
        # --------------------------------------------------
        #
        # GRPO was trained from the SFT checkpoint.
        #
        # The GRPO checkpoint should therefore be
        # applied on top of the SFT model.
        # --------------------------------------------------

        print(
            "\nLoading GRPO adapter..."
        )

        if not GRPO_CHECKPOINT.exists():

            raise FileNotFoundError(
                f"GRPO checkpoint not found: "
                f"{GRPO_CHECKPOINT}"
            )


        # --------------------------------------------------
        # Load GRPO adapter as the active adapter
        # --------------------------------------------------

        self.model.load_adapter(

            str(GRPO_CHECKPOINT),

            adapter_name="grpo"

        )


        self.model.set_adapter(
            "grpo"
        )


        # --------------------------------------------------
        # Evaluation mode
        # --------------------------------------------------

        self.model.eval()


        # --------------------------------------------------
        # Device
        # --------------------------------------------------

        if self.device.type == "cuda":

            self.model.to(
                self.device
            )


        # --------------------------------------------------
        # Prompt builder
        # --------------------------------------------------

        self.prompt_builder = (
            PromptBuilder()
        )


        print(
            "\nGRPO model loaded successfully."
        )


    # ======================================================
    # Generate One Solution
    # ======================================================

    @torch.no_grad()
    def generate(
        self,
        sample
    ):

        # --------------------------------------------------
        # Build inference prompt
        # --------------------------------------------------

        prompt = (
            self.prompt_builder
            .build_inference_prompt(
                sample
            )
        )


        # --------------------------------------------------
        # Tokenize
        # --------------------------------------------------

        inputs = self.tokenizer(

            prompt,

            return_tensors="pt",

            truncation=True,

            max_length=(
                MODEL_CONFIG.MAX_INPUT_LENGTH
            )

        )


        inputs = {

            key: value.to(
                self.device
            )

            for key, value in inputs.items()

        }


        # --------------------------------------------------
        # Generate
        # --------------------------------------------------

        generation_kwargs = {

            "max_new_tokens":
                MAX_NEW_TOKENS,

            "do_sample":
                DO_SAMPLE,

            "pad_token_id":
                self.tokenizer.pad_token_id,

            "eos_token_id":
                self.tokenizer.eos_token_id

        }


        # --------------------------------------------------
        # Add sampling parameters only if sampling
        # is enabled.
        #
        # With DO_SAMPLE=False these parameters are
        # intentionally not passed to generate().
        # --------------------------------------------------

        if DO_SAMPLE:

            generation_kwargs.update({

                "temperature":
                    TEMPERATURE,

                "top_p":
                    TOP_P

            })


        generated_ids = (
            self.model.generate(

                **inputs,

                **generation_kwargs

            )
        )


        # --------------------------------------------------
        # Remove prompt tokens
        # --------------------------------------------------

        input_length = (
            inputs["input_ids"].shape[1]
        )


        generated_tokens = (
            generated_ids[
                0,
                input_length:
            ]
        )


        # --------------------------------------------------
        # Decode
        # --------------------------------------------------

        generated_text = (
            self.tokenizer.decode(

                generated_tokens,

                skip_special_tokens=True

            )
        )


        return generated_text.strip()


    # ======================================================
    # Run Test Set
    # ======================================================

    def run(self):

        # --------------------------------------------------
        # Load test dataset
        # --------------------------------------------------

        if not TEST_DATASET.exists():

            raise FileNotFoundError(

                f"Test dataset not found: "
                f"{TEST_DATASET}"

            )


        with open(

            TEST_DATASET,

            "r",

            encoding="utf-8"

        ) as f:

            test_samples = json.load(f)


        print(
            f"\nTest samples loaded: "
            f"{len(test_samples)}"
        )


        # --------------------------------------------------
        # Output directory
        # --------------------------------------------------

        OUTPUT_DIR.mkdir(

            parents=True,

            exist_ok=True

        )


        predictions = []


        # --------------------------------------------------
        # Generate predictions
        # --------------------------------------------------

        for sample in tqdm(

            test_samples,

            desc="Generating GRPO predictions"

        ):

            try:

                generated_code = (
                    self.generate(
                        sample
                    )
                )


                predictions.append({

                    "problem_id":
                        sample.get(
                            "problem_id"
                        ),

                    "question":
                        sample.get(
                            "question"
                        ),

                    "generated_code":
                        generated_code,

                    "reference_solution":
                        sample.get(
                            "solution"
                        )

                })


            except Exception as e:

                print(

                    f"\nError on "
                    f"{sample.get('problem_id')}: "
                    f"{e}"

                )


                predictions.append({

                    "problem_id":
                        sample.get(
                            "problem_id"
                        ),

                    "question":
                        sample.get(
                            "question"
                        ),

                    "generated_code":
                        "",

                    "reference_solution":
                        sample.get(
                            "solution"
                        ),

                    "error":
                        str(e)

                })


        # --------------------------------------------------
        # Save predictions
        # --------------------------------------------------

        with open(

            OUTPUT_FILE,

            "w",

            encoding="utf-8"

        ) as f:

            json.dump(

                predictions,

                f,

                indent=2,

                ensure_ascii=False

            )


        # --------------------------------------------------
        # Print results
        # --------------------------------------------------

        print(
            "\n" + "=" * 60
        )

        print(
            "GRPO INFERENCE COMPLETE"
        )

        print(
            "=" * 60
        )

        print(
            f"Predictions: "
            f"{len(predictions)}"
        )

        print(
            f"Saved to: "
            f"{OUTPUT_FILE}"
        )

        print(
            "=" * 60
        )


# ==========================================================
# Main
# ==========================================================

if __name__ == "__main__":

    inference = GRPOInference()

    inference.run()