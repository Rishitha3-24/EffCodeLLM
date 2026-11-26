import json

from data_pipeline.prompt_builder import PromptBuilder
from data_pipeline.tokenizer import CodeTokenizer
from configs.model_config import MODEL_CONFIG


DATASET = "data_pipeline/processed/train_clean.json"

PROMPT_LIMIT = MODEL_CONFIG.MAX_INPUT_LENGTH
RESPONSE_LIMIT = MODEL_CONFIG.MAX_OUTPUT_LENGTH


def main():
    with open(DATASET, "r", encoding="utf-8") as f:
        data = json.load(f)

    builder = PromptBuilder()
    tokenizer = CodeTokenizer()

    long_prompts = []
    long_responses = []

    for sample in data:
        training_sample = builder.build_training_sample(sample)

        prompt = training_sample["prompt"]
        response = training_sample["response"]

        prompt_ids = tokenizer.tokenizer(
            prompt,
            add_special_tokens=True,
            truncation=False,
        )["input_ids"]

        response_ids = tokenizer.tokenizer(
            response,
            add_special_tokens=False,
            truncation=False,
        )["input_ids"]

        prompt_len = len(prompt_ids)
        response_len = len(response_ids)

        if prompt_len > PROMPT_LIMIT:
            long_prompts.append(
                (sample.get("problem_id"), prompt_len, len(prompt), len(response))
            )

        if response_len > RESPONSE_LIMIT:
            long_responses.append(
                (sample.get("problem_id"), response_len, len(response))
            )

    print("=" * 70)
    print("OVERSIZED TRAINING SAMPLES")
    print("=" * 70)

    print("\nPROMPTS OVER LIMIT")
    print("-" * 70)

    for item in long_prompts:
        print(
            f"Problem {item[0]} | "
            f"prompt_tokens={item[1]} | "
            f"prompt_chars={item[2]} | "
            f"response_chars={item[3]}"
        )

    print("\nRESPONSES OVER LIMIT")
    print("-" * 70)

    for item in long_responses:
        print(
            f"Problem {item[0]} | "
            f"response_tokens={item[1]} | "
            f"response_chars={item[2]}"
        )

    # Specifically inspect the extreme outlier
    print("\n" + "=" * 70)
    print("EXTREME RESPONSE OUTLIER")
    print("=" * 70)

    for sample in data:
        if str(sample.get("problem_id")) == "3865":
            training_sample = builder.build_training_sample(sample)

            print(f"Problem ID: {sample.get('problem_id')}")
            print(f"Question characters: {len(sample.get('question', ''))}")
            print(f"Solution characters: {len(training_sample['response'])}")
            print("\nFIRST 2000 CHARACTERS OF SOLUTION:")
            print(training_sample["response"][:2000])

            print("\nLAST 1000 CHARACTERS OF SOLUTION:")
            print(training_sample["response"][-1000:])
            break


if __name__ == "__main__":
    main()