import json
import ast
from pathlib import Path

INPUT_FILE = Path("data_pipeline/processed/train.json")
OUTPUT_FILE = Path("data_pipeline/processed/train_final.json")

MAX_SOLUTION_TOKENS = 768


def is_valid_python(code):
    """Check whether Python code is syntactically valid."""
    try:
        ast.parse(code)
        return True
    except (SyntaxError, ValueError, TypeError):
        return False


def count_tokens(tokenizer, text):
    """Count tokens without adding special tokens."""
    return len(tokenizer.encode(text, add_special_tokens=False))


def main():
    # Import your project's tokenizer
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        "Qwen/Qwen2.5-Coder-1.5B",
        trust_remote_code=True
    )

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    final_data = []

    removed_no_valid = []
    removed_too_long = []

    original_retained = 0
    alternate_selected = 0

    for sample in data:

        solutions = sample.get("solution", [])

        if isinstance(solutions, str):
            solutions = [solutions]

        candidates = []

        for idx, solution in enumerate(solutions):

            if not solution:
                continue

            solution = str(solution).strip()

            # Remove markdown fences if present
            if solution.startswith("```python"):
                solution = solution[len("```python"):].strip()
            elif solution.startswith("```"):
                solution = solution[3:].strip()

            if solution.endswith("```"):
                solution = solution[:-3].strip()

            # First: syntax validity
            if not is_valid_python(solution):
                continue

            # Second: token length
            token_count = count_tokens(tokenizer, solution)

            if token_count <= MAX_SOLUTION_TOKENS:
                candidates.append(
                    {
                        "index": idx,
                        "solution": solution,
                        "tokens": token_count,
                    }
                )

        # No usable solution <=768 tokens
        if not candidates:

            # Check whether there was at least a valid Python solution
            any_valid = False

            for solution in solutions:
                if not solution:
                    continue

                solution = str(solution).strip()

                if is_valid_python(solution):
                    any_valid = True
                    break

            if any_valid:
                removed_too_long.append(sample.get("problem_id"))
            else:
                removed_no_valid.append(sample.get("problem_id"))

            continue

        # Pick SHORTEST valid solution <=768
        candidates.sort(key=lambda x: x["tokens"])

        best = candidates[0]

        if best["index"] == 0:
            original_retained += 1
        else:
            alternate_selected += 1

        # Copy sample so we don't modify original data
        cleaned_sample = dict(sample)

        # Keep solution in the same format expected by your pipeline
        cleaned_sample["solution"] = [best["solution"]]

        final_data.append(cleaned_sample)

    # Save
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(
            final_data,
            f,
            indent=2,
            ensure_ascii=False
        )

    print("=" * 70)
    print("FINAL TRAINING DATA")
    print("=" * 70)

    print(f"Original samples              : {len(data)}")
    print(f"Final samples                 : {len(final_data)}")
    print(f"Original solution[0] retained : {original_retained}")
    print(f"Alternate solution selected   : {alternate_selected}")
    print(f"Removed: only >768 tokens     : {len(removed_too_long)}")
    print(f"Removed: no valid solution     : {len(removed_no_valid)}")

    print()
    print("Expected:")
    print("  Final samples should be around 3328")
    print()

    print(f"Saved to:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()