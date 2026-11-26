import json

from data_pipeline.prompt_builder import PromptBuilder
from data_pipeline.tokenizer import CodeTokenizer

DATASET = "data_pipeline/processed/train.json"
LIMIT = 768


def valid_python(code):
    try:
        compile(str(code), "<solution>", "exec")
        return True
    except Exception:
        return False


def main():
    with open(DATASET, "r", encoding="utf-8") as f:
        data = json.load(f)

    tokenizer = CodeTokenizer()

    recovered = []
    short_valid = 0
    needs_long_solution = 0
    no_valid = 0

    for sample in data:
        solutions = sample.get("solution", [])

        if isinstance(solutions, str):
            solutions = [solutions]

        candidates = []

        for i, solution in enumerate(solutions):
            if solution is None:
                continue

            solution = str(solution).strip()

            if not solution:
                continue

            if not valid_python(solution):
                continue

            ids = tokenizer.tokenizer(
                solution,
                add_special_tokens=False,
                truncation=False,
            )["input_ids"]

            candidates.append((len(ids), i, solution))

        if not candidates:
            no_valid += 1
            continue

        candidates.sort(key=lambda x: x[0])

        best_len, best_idx, best_code = candidates[0]

        if best_len <= LIMIT:
            short_valid += 1

            if best_idx != 0:
                recovered.append(
                    (
                        sample.get("problem_id"),
                        best_idx,
                        best_len,
                        len(candidates),
                    )
                )
        else:
            needs_long_solution += 1

    print("=" * 70)
    print("SOLUTION LENGTH / QUALITY AUDIT")
    print("=" * 70)

    print(f"Total problems              : {len(data)}")
    print(f"Problems with <=768 solution: {short_valid}")
    print(f"Need >768 tokens            : {needs_long_solution}")
    print(f"No valid solution            : {no_valid}")
    print(f"Could recover shorter target : {len(recovered)}")

    print("\nEXAMPLES WHERE ANOTHER SOLUTION IS SHORTER:")
    print("-" * 70)

    for item in recovered[:50]:
        print(
            f"Problem {item[0]} | "
            f"selected solution #{item[1]} | "
            f"tokens={item[2]} | "
            f"valid candidates={item[3]}"
        )


if __name__ == "__main__":
    main()