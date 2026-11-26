import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# PROJECT IMPORTS
# ============================================================

from data_pipeline.prompt_builder import PromptBuilder


# ============================================================
# CONFIG
# ============================================================

BASE_MODEL = "Qwen/Qwen2.5-Coder-1.5B"

DC_GRPO_CHECKPOINT = (
    PROJECT_ROOT / "checkpoints" / "grpo" / "final"
)

MAX_INPUT_LENGTH = 2048
MAX_NEW_TOKENS = 768

TEMPERATURE = 0.8
TOP_P = 0.95
TOP_K = 50


# ============================================================
# CODE EXTRACTION
# ============================================================

def extract_code(text):
    """
    Remove markdown code fences if the model
    returns code inside ```python ... ```.
    """

    text = text.strip()

    if "```python" in text:

        text = text.split("```python", 1)[1]

        if "```" in text:
            text = text.split("```", 1)[0]

    elif "```" in text:

        text = text.split("```", 1)[1]

        if "```" in text:
            text = text.split("```", 1)[0]

    return text.strip()


# ============================================================
# EFFCODELLM
# ============================================================

class EffCodeLLM:

    def __init__(self):

        # ----------------------------------------------------
        # Device
        # ----------------------------------------------------

        self.device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        print(f"Using device: {self.device}")

        if torch.cuda.is_available():

            print(
                f"GPU: "
                f"{torch.cuda.get_device_name(0)}"
            )

        # ----------------------------------------------------
        # Tokenizer
        # ----------------------------------------------------

        print("Loading tokenizer...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            BASE_MODEL,
            trust_remote_code=True
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = (
                self.tokenizer.eos_token
            )

        # ----------------------------------------------------
        # Base model
        # ----------------------------------------------------

        print("Loading base model...")

        self.model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            torch_dtype=(
                torch.float16
                if self.device == "cuda"
                else torch.float32
            ),
            device_map="auto" if self.device == "cuda" else None,
            trust_remote_code=True
        )

        # ----------------------------------------------------
        # DC-GRPO LoRA adapter
        # ----------------------------------------------------

        print("Loading DC-GRPO adapter...")

        self.model = PeftModel.from_pretrained(
            self.model,
            str(DC_GRPO_CHECKPOINT)
        )

        # Merge LoRA adapter into base model
        print("Merging DC-GRPO adapter...")

        self.model = self.model.merge_and_unload()

        self.model.eval()

        # ----------------------------------------------------
        # Prompt builder
        # ----------------------------------------------------

        self.prompt_builder = PromptBuilder()

        # ----------------------------------------------------
        # Generation configuration
        # ----------------------------------------------------

        self.max_input_length = MAX_INPUT_LENGTH
        self.max_new_tokens = MAX_NEW_TOKENS

        self.temperature = TEMPERATURE
        self.top_p = TOP_P
        self.top_k = TOP_K

        print("✓ EffCodeLLM loaded successfully.")

    # ========================================================
    # GENERATE ONE SOLUTION
    # ========================================================

    def generate(self, problem):

        prompt = self.prompt_builder.build_inference_prompt(
            {
                "question": problem
            }
        )

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_input_length
        )

        inputs = {
            key: value.to(self.model.device)
            for key, value in inputs.items()
        }

        with torch.no_grad():

            outputs = self.model.generate(
                **inputs,

                max_new_tokens=self.max_new_tokens,

                do_sample=True,

                temperature=self.temperature,

                top_p=self.top_p,

                top_k=self.top_k,

                pad_token_id=self.tokenizer.pad_token_id,

                eos_token_id=self.tokenizer.eos_token_id
            )

        # Only decode newly generated tokens
        input_length = inputs["input_ids"].shape[1]

        generated_tokens = outputs[
            0
        ][input_length:]

        generated_text = self.tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True
        )

        return extract_code(generated_text)

    # ========================================================
    # GENERATE GROUP OF 5
    # ========================================================

    def generate_candidates(
        self,
        problem,
        num_candidates=5
    ):
        """
        Generate multiple candidate solutions for
        the same programming problem.

        This mirrors the group-based candidate
        generation used in GRPO.
        """

        candidates = []

        for i in range(num_candidates):

            print(
                f"Generating candidate "
                f"{i + 1}/{num_candidates}..."
            )

            code = self.generate(problem)

            candidates.append(
                {
                    "candidate": i + 1,
                    "code": code
                }
            )

        return candidates


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    generator = EffCodeLLM()

    problem = """
    Given an integer N, write a program to print
    all prime numbers from 2 to N.
    """

    candidates = generator.generate_candidates(
        problem,
        num_candidates=5
    )

    for candidate in candidates:

        print("\n")
        print("=" * 70)
        print(
            f"CANDIDATE {candidate['candidate']}"
        )
        print("=" * 70)

        print(candidate["code"])