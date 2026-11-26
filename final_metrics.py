import json
import statistics
from pathlib import Path

path = Path("checkpoints/grpo/grpo_377_problem_eval.json")

with open(path, "r", encoding="utf-8") as f:
    data = json.load(f)

results = data["problem_results"]
total = len(results)

pass1_count = sum(bool(r["pass@1"]) for r in results)
pass5_count = sum(bool(r["pass@5"]) for r in results)

correctness_values = [
    score
    for r in results
    for score in r["correctness"]
]

eff1_values = []
eff5_values = []

for r in results:
    correctness = r["passed_all"]
    efficiency = r["efficiency"]

    # Efficiency of the first candidate, only if fully correct
    eff1 = efficiency[0] if correctness[0] else 0.0
    eff1_values.append(eff1)

    # Best efficiency among fully correct candidates
    valid_efficiencies = [
        score
        for score, passed in zip(efficiency, correctness)
        if passed
    ]

    eff5_values.append(
        max(valid_efficiencies) if valid_efficiencies else 0.0
    )

final_metrics = {
    "problems_evaluated": total,
    "samples_per_problem": 5,
    "pass@1_count": pass1_count,
    "pass@1": pass1_count / total,
    "pass@5_count": pass5_count,
    "pass@5": pass5_count / total,
    "eff@1": statistics.mean(eff1_values),
    "eff@5": statistics.mean(eff5_values),
    "avg_candidate_correctness": statistics.mean(correctness_values),
}

data["final_metrics"] = final_metrics

# Save to a NEW file to preserve the original results
output_path = path.with_name("grpo_377_problem_eval_with_metrics.json")

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=4)

print("\n========== FINAL GRPO RESULTS ==========")
for key, value in final_metrics.items():
    print(f"{key}: {value}")

print(f"\nSaved metrics to: {output_path}")