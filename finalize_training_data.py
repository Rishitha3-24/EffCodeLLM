import json
import ast
from pathlib import Path

from transformers import AutoTokenizer


INPUT_FILE = Path("data_pipeline/processed/train.json")
OUTPUT_FILE = Path("data_pipeline/processed/train_final.json")

MODEL_NAME = "Qwen/Qwen2.5-Coder-1.5B"
MAX_OUTPUT_LENGTH = 768


tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


def is_compile_valid(code):
    try:
        compile(code, "<string>", "exec")
        return True
    except Exception:
        return False


def token_count(code):
    return len(
        tokenizer(
            code,
            add_special_tokens=False
        )["input_ids"]
    )


with open(INPUT_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)


final_data = []

removed_no_valid = 0
removed_too_long = 0
selected_alternative = 0


for sample in data:

    solutions = sample.get("solution", [])

    if isinstance(solutions, str):
        solutions = [solutions]

    valid_candidates = []

    for idx, solution in enumerate(solutions):

        if not solution:
            continue

        solution = str(solution).strip()

        if not solution:
            continue

        if not is_compile_valid(solution):
            continue

        tokens = token_count(solution)

        if tokens <= MAX_OUTPUT_LENGTH:
            valid_candidates.append(
                (tokens, idx, solution)
            )

    # No usable solution
    if not valid_candidates:

        # Check whether there were compile-valid solutions
        any_valid = any(
            is_compile_valid(str(s).strip())
            for s in solutions
            if s
        )

        if any_valid:
            removed_too_long += 1
        else:
            removed_no_valid += 1

        continue

    # Shortest valid solution
    valid_candidates.sort(key=lambda x: x[0])

    tokens, selected_idx, selected_solution = valid_candidates[0]

    if selected_idx != 0:
        selected_alternative += 1

    new_sample = dict(sample)

    # Replace solutions with the selected clean solution
    new_sample["solution"] = [selected_solution]

    final_data.append(new_sample)


with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(
        final_data,
        f,
        indent=2,
        ensure_ascii=False
    )


print("=" * 60)
print("FINAL DATASET CREATED")
print("=" * 60)

print(f"Original samples       : {len(data)}")
print(f"Final samples          : {len(final_data)}")
print(f"Removed no valid       : {removed_no_valid}")
print(f"Removed too long       : {removed_too_long}")
print(f"Alternative solution   : {selected_alternative}")
print(f"Saved to               : {OUTPUT_FILE}")
print("=" * 60)