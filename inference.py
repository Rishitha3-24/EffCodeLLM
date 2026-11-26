"""
inference.py

Inference pipeline for the SFT CodeAlchemist model.

Loads:
    - Base Qwen2.5-Coder model
    - Trained LoRA adapter from checkpoints/sft

Evaluates:
    - Held-out test problems

Important:
    Reference solutions are NEVER given to the model.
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

OUTPUT_DIR = Path(
    "outputs/predictions"
)

OUTPUT_FILE = (
    OUTPUT_DIR / "sft_predictions.json"
)


# ==========================================================
# Generation Configuration
# ==========================================================

MAX_NEW_TOKENS = MODEL_CONFIG.MAX_GENERATION_LENGTH

TOP_P = 1.0

DO_SAMPLE = False


# ==========================================================
# Inference
# ==========================================================

class SFTInference:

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
        # Load TRAINED LoRA ADAPTER
        # --------------------------------------------------

        print(
            "\nLoading trained SFT adapter..."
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
        # Evaluation mode
        # --------------------------------------------------

        self.model.eval()


        # --------------------------------------------------
        # Device
        # --------------------------------------------------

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
            "\nSFT model loaded successfully."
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

        prompt_ids = self.tokenizer.encode(
            prompt,
            add_special_tokens=True
        )


        # --------------------------------------------------
        # Handle oversized prompts
        # --------------------------------------------------
        #
        # Keep:
        #   - beginning of problem
        #   - final instructions / ### SOLUTION
        #
        # instead of blindly truncating the end.
        # --------------------------------------------------

        max_input_length = (
            MODEL_CONFIG.MAX_INPUT_LENGTH
        )

        if len(prompt_ids) > max_input_length:

            tail_length = 128

            head_length = (
                max_input_length
                - tail_length
            )

            prompt_ids = (
                prompt_ids[:head_length]
                + prompt_ids[-tail_length:]
            )


        # --------------------------------------------------
        # Convert to tensors
        # --------------------------------------------------

        input_ids = torch.tensor(
            [prompt_ids],
            dtype=torch.long,
            device=self.device
        )

        attention_mask = torch.ones_like(
            input_ids
        )


        # --------------------------------------------------
        # Generate
        # --------------------------------------------------

        outputs = self.model.generate(

            input_ids=input_ids,

            attention_mask=attention_mask,

            max_new_tokens=MAX_NEW_TOKENS,

            top_p=TOP_P,

            do_sample=DO_SAMPLE,

            pad_token_id=(
                self.tokenizer.pad_token_id
            ),

            eos_token_id=(
                self.tokenizer.eos_token_id
            )

        )


        # --------------------------------------------------
        # Remove prompt tokens
        # --------------------------------------------------

        input_length = (
            input_ids.shape[1]
        )

        generated_tokens = (
            outputs[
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

            test_samples[:5],

            desc="Generating"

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


        print(
            "\n" + "=" * 60
        )

        print(
            "INFERENCE COMPLETE"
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

    inference = SFTInference()

    inference.run()