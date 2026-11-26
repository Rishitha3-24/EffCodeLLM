import json

from data_pipeline.prompt_builder import PromptBuilder
from configs.model_config import MODEL_CONFIG
from transformers import AutoTokenizer


DATASET_PATH = "data_pipeline/processed/train_final.json"


def main():

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    if isinstance(dataset, dict):
        dataset = dataset.get("data", dataset.get("samples", []))

    if not dataset:
        raise ValueError("No samples found in the dataset.")

    sample = dataset[0]

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_CONFIG.MODEL_ID,
        trust_remote_code=MODEL_CONFIG.TRUST_REMOTE_CODE,
    )

    builder = PromptBuilder(tokenizer=tokenizer)

    prompt = builder.build_inference_prompt(sample)

    print("=" * 70)
    print("GENERATED PROMPT")
    print("=" * 70)
    print(prompt)

    print("\n" + "=" * 70)
    print("PROMPT TOKEN COUNT")
    print("=" * 70)

    tokenized = tokenizer(
        prompt,
        add_special_tokens=False,
    )

    print(len(tokenized["input_ids"]))


if __name__ == "__main__":
    main()