from pathlib import Path
import json
from collections import Counter

TEST_DIR = Path("data_pipeline/raw/APPS/APPS/test")

counts = Counter()
solution_problems = 0
missing_category = 0

for problem_dir in TEST_DIR.iterdir():

    if not problem_dir.is_dir():
        continue

    # Only consider problems that have solutions.json
    solutions_path = problem_dir / "solutions.json"

    if not solutions_path.exists():
        continue

    solution_problems += 1

    # Read metadata
    metadata_path = problem_dir / "metadata.json"

    if not metadata_path.exists():
        missing_category += 1
        continue

    try:
        with open(
            metadata_path,
            "r",
            encoding="utf-8"
        ) as f:
            metadata = json.load(f)

    except Exception:
        missing_category += 1
        continue

    # Find category
    category = metadata.get("category")

    if category is None:
        category = metadata.get("problem_type")

    if category is None:
        category = metadata.get("difficulty")

    if category is None:
        missing_category += 1
        continue

    category = str(category).strip().lower()

    # Normalize category names
    if "intro" in category:
        counts["Introductory"] += 1

    elif "interview" in category:
        counts["Interview"] += 1

    elif "competition" in category:
        counts["Competition"] += 1

    else:
        counts[category] += 1


print("=" * 50)
print("APPS TEST DATASET — PROBLEMS WITH SOLUTIONS")
print("=" * 50)

print(f"Problems with solutions: {solution_problems}")

print()

print("Category counts:")

for category, count in counts.items():
    print(f"{category}: {count}")

print()

print(f"Missing/unknown category: {missing_category}")

print("=" * 50)