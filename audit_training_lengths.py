import json
import numpy as np

from configs.model_config import MODEL_CONFIG
from data_pipeline.prompt_builder import PromptBuilder
from data_pipeline.tokenizer import CodeTokenizer


DATASET = "data_pipeline/processed/train_clean.json"


def main():
    with open(DATASET, "r", encoding="utf-8") as f:
        data = json.load(f)

    tokenizer = CodeTokenizer()
    builder = PromptBuilder()

    prompt_lengths = []
    response_lengths = []

    response_over_limit = []
    prompt_over_limit = []

    for sample in data:
        training_sample = builder.build_training_sample(sample)

        prompt = training_sample["prompt"]
        response = training_sample["response"]

        prompt_tokens = tokenizer.tokenizer(
            prompt,
            add_special_tokens=True,
            truncation=False,
        )["input_ids"]

        response_tokens = tokenizer.tokenizer(
            response,
            add_special_tokens=False,
            truncation=False,
        )["input_ids"]

        p_len = len(prompt_tokens)
        r_len = len(response_tokens)

        prompt_lengths.append(p_len)
        response_lengths.append(r_len)

        if p_len > MODEL_CONFIG.MAX_INPUT_LENGTH:
            prompt_over_limit.append(
                (sample.get("problem_id"), p_len)
            )

        if r_len > MODEL_CONFIG.MAX_OUTPUT_LENGTH:
            response_over_limit.append(
                (sample.get("problem_id"), r_len)
            )

    print("=" * 60)
    print("TRAINING LENGTH AUDIT")
    print("=" * 60)

    print(f"Samples: {len(data)}")

    print("\nPROMPT TOKENS")
    print(f"Max       : {max(prompt_lengths)}")
    print(f"Mean      : {np.mean(prompt_lengths):.1f}")
    print(f"Median    : {np.median(prompt_lengths):.1f}")
    print(f"P95       : {np.percentile(prompt_lengths, 95):.1f}")
    print(f"Over {MODEL_CONFIG.MAX_INPUT_LENGTH}: {len(prompt_over_limit)}")

    print("\nRESPONSE TOKENS")
    print(f"Max       : {max(response_lengths)}")
    print(f"Mean      : {np.mean(response_lengths):.1f}")
    print(f"Median    : {np.median(response_lengths):.1f}")
    print(f"P95       : {np.percentile(response_lengths, 95):.1f}")
    print(f"Over {MODEL_CONFIG.MAX_OUTPUT_LENGTH}: {len(response_over_limit)}")

    if prompt_over_limit:
        print("\nPROMPTS OVER LIMIT:")
        print(prompt_over_limit[:20])

    if response_over_limit:
        print("\nRESPONSES OVER LIMIT:")
        print(response_over_limit[:20])


if __name__ == "__main__":
    main()