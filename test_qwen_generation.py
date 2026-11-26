"""
test_qwen_generation.py

Test Qwen code generation using CodeAlchemist's prompt builder
and the trained SFT LoRA adapter.

Pipeline:
    1. Load a sample from the processed dataset.
    2. Load the Qwen foundation model and tokenizer.
    3. Attach the trained SFT LoRA adapter.
    4. Build the inference prompt.
    5. Generate a solution.
    6. Save the generated solution.
    7. Check whether the generated code compiles.

Run:
    python test_qwen_gen.py
"""

import ast
import json
import torch

from pathlib import Path
from peft import PeftModel

from configs.model_config import MODEL_CONFIG
from models.base.model_factory import ModelFactory
from data_pipeline.prompt_builder import PromptBuilder


# ==========================================================
# CONFIGURATION
# ==========================================================

DATASET_PATH = Path("data_pipeline/processed/train_final.json")

SFT_CHECKPOINT_PATH = Path(MODEL_CONFIG.SFT_CHECKPOINT)

OUTPUT_PATH = Path("qwen_generated_solution.py")

MAX_NEW_TOKENS = 512

TEMPERATURE = 0.7
TOP_P = 0.95


# ==========================================================
# LOAD DATASET SAMPLE
# ==========================================================

def load_sample():
    """Load one problem from the processed dataset."""

    if not DATASET_PATH.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH.resolve()}"
        )

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    if isinstance(dataset, dict):
        dataset = dataset.get(
            "data",
            dataset.get("samples", [])
        )

    if not isinstance(dataset, list) or not dataset:
        raise ValueError(
            "Dataset must contain a non-empty list of samples."
        )

    sample = dataset[0]

    if not isinstance(sample, dict):
        raise ValueError(
            "The first dataset sample must be a dictionary."
        )

    if not sample.get("question"):
        raise ValueError(
            "The selected sample does not contain a question."
        )

    return sample


# ==========================================================
# LOAD FOUNDATION MODEL AND SFT ADAPTER
# ==========================================================

def load_sft_model():
    """
    Load the foundation model and attach the trained SFT adapter.

    This assumes ModelFactory.load() returns the foundation model
    without already attaching the SFT adapter.
    """

    if not SFT_CHECKPOINT_PATH.is_dir():
        raise FileNotFoundError(
            "SFT checkpoint directory not found:\n"
            f"{SFT_CHECKPOINT_PATH.resolve()}"
        )

    adapter_config = SFT_CHECKPOINT_PATH / "adapter_config.json"

    if not adapter_config.is_file():
        raise FileNotFoundError(
            "adapter_config.json was not found in:\n"
            f"{SFT_CHECKPOINT_PATH.resolve()}\n"
            "Check how the SFT checkpoint was saved."
        )

    print("\nLoading foundation model...")

    model, tokenizer = ModelFactory.load()

    print("\nLoading trained SFT LoRA adapter...")

    model = PeftModel.from_pretrained(
        model,
        str(SFT_CHECKPOINT_PATH),
        is_trainable=False,
    )

    model.eval()

    # Ensure the model and tokenizer agree on the padding token.
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError(
                "Tokenizer has neither a padding token nor an EOS token."
            )

        tokenizer.pad_token = tokenizer.eos_token

    model.config.pad_token_id = tokenizer.pad_token_id

    print("Foundation model loaded.")
    print(f"SFT adapter: {SFT_CHECKPOINT_PATH.resolve()}")
    print(f"Device: {MODEL_CONFIG.DEVICE}")
    print(f"Tokenizer padding token ID: {tokenizer.pad_token_id}")

    return model, tokenizer


# ==========================================================
# GENERATE SOLUTION
# ==========================================================

def generate_solution(model, tokenizer, sample):
    """Generate a solution for the selected programming problem."""

    print("\nBuilding inference prompt...")

    prompt_builder = PromptBuilder(tokenizer=tokenizer)

    prompt = prompt_builder.build_inference_prompt(sample)

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=False,
        add_special_tokens=False,
    )

    # The model may be dispatched across devices by device_map='auto'.
    # Send inputs to the device holding the input embeddings.
    input_device = model.get_input_embeddings().weight.device

    inputs = {
        key: value.to(input_device)
        for key, value in inputs.items()
    }

    input_tokens = inputs["input_ids"].shape[1]

    # Prefer the model's configuration, with a fallback for models
    # whose configuration exposes only max_position_embeddings.
    model_config = model.config

    max_context = getattr(
        model_config,
        "max_position_embeddings",
        None,
    )

    if max_context is None:
        max_context = getattr(
            model_config,
            "max_sequence_length",
            None,
        )

    if max_context is not None:
        available_tokens = max_context - input_tokens

        if available_tokens <= 0:
            raise ValueError(
                f"Prompt length ({input_tokens}) exceeds the "
                f"available context length ({max_context})."
            )

        max_new_tokens = min(
            MAX_NEW_TOKENS,
            available_tokens,
        )
    else:
        max_new_tokens = MAX_NEW_TOKENS

    print(f"Problem: {sample['question'][:200]}...")
    print(f"Input tokens: {input_tokens}")
    print(f"Maximum new tokens: {max_new_tokens}")

    generation_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": True,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }

    print("\nGenerating solution...")

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            **generation_kwargs,
        )

    # Decoder-only models return the prompt followed by new tokens.
    generated_tokens = output[0, input_tokens:]

    generated_text = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True,
    ).strip()

    if not generated_text:
        raise RuntimeError(
            "The model generated an empty response."
        )

    return prompt, generated_text


# ==========================================================
# BASIC CODE VALIDATION
# ==========================================================

def validate_generated_code(code):
    """
    Perform a syntax-only validation.

    This does not prove that the solution is logically correct.
    """

    try:
        ast.parse(code)
        print("\nSyntax check: PASSED")
        return True

    except SyntaxError as error:
        print("\nSyntax check: FAILED")
        print(f"Line: {error.lineno}")
        print(f"Error: {error.msg}")
        return False


# ==========================================================
# MAIN
# ==========================================================

def main():

    print("=" * 70)
    print("CODEALCHEMIST - QWEN SFT GENERATION TEST")
    print("=" * 70)

    # 1. Load problem
    print("\n[1/5] Loading dataset sample...")

    sample = load_sample()

    print("Sample loaded successfully.")

    # 2. Load model and SFT adapter
    print("\n[2/5] Loading model and SFT adapter...")

    model, tokenizer = load_sft_model()

    # 3. Generate solution
    print("\n[3/5] Generating solution...")

    prompt, generated_text = generate_solution(
        model,
        tokenizer,
        sample,
    )

    # 4. Display output
    print("\n" + "=" * 70)
    print("GENERATED RESPONSE")
    print("=" * 70)

    print(generated_text)

    # Save the raw generated response for debugging.
    OUTPUT_PATH.write_text(
        generated_text + "\n",
        encoding="utf-8",
    )

    print(f"\nRaw response saved to: {OUTPUT_PATH.resolve()}")

    # 5. Validate syntax
    print("\n[4/5] Checking Python syntax...")

    syntax_valid = validate_generated_code(generated_text)

    print("\n[5/5] Test summary")
    print("-" * 70)
    print(f"SFT adapter loaded: YES")
    print(f"Input tokens: generated prompt was used")
    print(f"Generated characters: {len(generated_text)}")
    print(f"Python syntax valid: {syntax_valid}")
    print(f"Output file: {OUTPUT_PATH.resolve()}")

    print("\nIMPORTANT:")
    print("Syntax validation does not establish correctness.")
    print("The generated solution must still be tested against")
    print("the problem's actual input/output test cases.")

    print("\nGeneration test completed.")


if __name__ == "__main__":
    main()