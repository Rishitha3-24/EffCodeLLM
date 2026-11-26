import json
import torch

from data_pipeline.prompt_builder import PromptBuilder
from data_pipeline.tokenizer import CodeTokenizer

DATASET_PATH = "data_pipeline/processed/train_final.json"


def main():
    print("=" * 60)
    print("CODEALCHEMIST TOKENIZER DIAGNOSTIC")
    print("=" * 60)

    # Load dataset
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        samples = json.load(f)

    if not samples:
        raise ValueError("Dataset is empty!")

    tokenizer = CodeTokenizer()
    prompt_builder = PromptBuilder()

    print(f"\nDataset samples: {len(samples)}")
    print(f"Tokenizer: {tokenizer.tokenizer.name_or_path}")
    print(f"Maximum input length: {tokenizer.max_input_length}")
    print(f"Maximum output length: {tokenizer.max_output_length}")
    print(f"Maximum sequence length: {tokenizer.max_sequence_length}")

    # Test several samples
    for idx in range(min(3, len(samples))):
        sample = samples[idx]

        training_sample = prompt_builder.build_training_sample(sample)

        prompt = training_sample["prompt"]
        response = training_sample["response"]

        encoded = tokenizer.encode_training_sample(
            prompt,
            response
        )

        input_ids = encoded["input_ids"][0]
        labels = encoded["labels"][0]
        attention_mask = encoded["attention_mask"][0]

        real_tokens = int(attention_mask.sum().item())
        supervised_tokens = int((labels != -100).sum().item())
        ignored_tokens = int((labels == -100).sum().item())

        prompt_tokens = tokenizer.token_count(prompt)
        response_tokens = tokenizer.token_count(response)

        print(f"\n--- Sample {idx + 1} ---")
        print(f"Problem ID: {sample.get('problem_id', 'N/A')}")
        print(f"Prompt tokens before truncation: {prompt_tokens}")
        print(f"Reference solution tokens before truncation: {response_tokens}")
        print(f"Actual non-padding tokens: {real_tokens}")
        print(f"Tokens contributing to loss: {supervised_tokens}")
        print(f"Ignored label positions: {ignored_tokens}")

        print("\nTensor shapes:")
        print(f"input_ids:      {tuple(encoded['input_ids'].shape)}")
        print(f"attention_mask: {tuple(encoded['attention_mask'].shape)}")
        print(f"labels:         {tuple(encoded['labels'].shape)}")

        # Verify tensor dimensions
        assert encoded["input_ids"].shape == encoded["labels"].shape
        assert encoded["input_ids"].shape == encoded["attention_mask"].shape

        # Verify padding is excluded from loss
        assert torch.all(labels[attention_mask == 0] == -100)

        # Verify at least one token contributes to the loss
        assert supervised_tokens > 0

        # Verify the labels are masked before the response
        response_start = real_tokens - supervised_tokens

        assert torch.all(labels[:response_start] == -100)

        # Verify that real response positions have valid labels
        assert torch.all(labels[response_start:real_tokens] != -100)

        print("Result: PASSED")

    print("\n" + "=" * 60)
    print("ALL TOKENIZER CHECKS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()