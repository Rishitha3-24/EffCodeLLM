import json

from data_pipeline.tokenizer import CodeTokenizer
from data_pipeline.prompt_builder import PromptBuilder


DATASET = r"data_pipeline\processed\train.json"


with open(DATASET, "r", encoding="utf-8") as f:
    data = json.load(f)


sample = data[0]

prompt_builder = PromptBuilder()
tokenizer = CodeTokenizer()

training_sample = prompt_builder.build_training_sample(sample)

prompt = training_sample["prompt"]
response = training_sample["response"]

print("=== TRAINING SAMPLE ===")
print("Prompt characters:", len(prompt))
print("Response characters:", len(response))

print("\n=== PROMPT START ===")
print(prompt[:1000])

print("\n=== RESPONSE START ===")
print(response[:1000])

encoded = tokenizer.encode_training_sample(
    prompt,
    response
)

print("\n=== TOKENIZER OUTPUT ===")
print("input_ids shape:", encoded["input_ids"].shape)
print("attention_mask shape:", encoded["attention_mask"].shape)
print("labels shape:", encoded["labels"].shape)

labels = encoded["labels"]

trainable_tokens = (labels != -100).sum().item()
ignored_tokens = (labels == -100).sum().item()

print("\n=== TOKEN COUNTS ===")
print("Total sequence length:", encoded["input_ids"].shape[-1])
print("Trainable response tokens:", trainable_tokens)
print("Ignored tokens:", ignored_tokens)

print("\n=== EXPECTED ===")
print("MAX_INPUT_LENGTH = 1024")
print("MAX_OUTPUT_LENGTH = 768")
print("Expected maximum sequence = 1792")


