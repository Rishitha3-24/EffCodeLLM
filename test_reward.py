"""
test_reward.py

Diagnostic test for the CodeAlchemist reward pipeline.

Tests whether the reward pipeline properly separates:
    - Correct solution
    - Empty solution
    - Invalid Python
    - Wrong solution
"""

import json

from rewards.reward_pipeline import RewardPipeline


# ======================================================
# LOAD TRAINING DATA
# ======================================================

with open(
    "data_pipeline/processed/train.json",
    "r",
    encoding="utf-8"
) as f:

    dataset = json.load(f)


# Use the first real APPS training problem
sample = dataset[0]


# ======================================================
# GET REFERENCE SOLUTION
# ======================================================

solutions = sample.get(
    "solution",
    []
)

if isinstance(solutions, list):

    if not solutions:
        raise ValueError(
            "No solutions found in the first training sample."
        )

    code = solutions[0]

else:

    code = str(solutions)


# ======================================================
# INPUT / OUTPUT DATA
# ======================================================

input_output = sample.get(
    "input_output",
    {}
)


# ======================================================
# INITIALIZE REWARD PIPELINE
# ======================================================

pipeline = RewardPipeline()


# ======================================================
# TEST CANDIDATES
# ======================================================

candidates = {

    # --------------------------------------------------
    # Known correct solution
    # --------------------------------------------------

    "REFERENCE SOLUTION": code,


    # --------------------------------------------------
    # Empty solution
    # --------------------------------------------------

    "EMPTY CODE": "",


    # --------------------------------------------------
    # Invalid Python
    # --------------------------------------------------

    "INVALID CODE": """
this is definitely not valid python
""",


    # --------------------------------------------------
    # Code that compiles but should be incorrect
    # --------------------------------------------------

    "WRONG SOLUTION": """
print(0)
""",

}


# ======================================================
# RUN REWARD SEPARATION TEST
# ======================================================

print("=" * 70)
print("CODEALCHEMIST REWARD SEPARATION TEST")
print("=" * 70)

print(
    f"Training samples available: {len(dataset)}"
)

print(
    "Testing sample: 1"
)

print("=" * 70)


results = []


for name, candidate_code in candidates.items():

    print()
    print("=" * 70)

    print(name)

    print("=" * 70)

    # --------------------------------------------------
    # Calculate reward
    # --------------------------------------------------

    result = pipeline.compute(

        code=candidate_code,

        input_output=input_output

    )

    results.append({
        "name": name,
        "compilation": result["compilation"],
        "correctness": result["correctness"],
        "efficiency": result["efficiency"],
        "reward": result["reward"]
    })

    # --------------------------------------------------
    # Display reward components
    # --------------------------------------------------

    print(
        f"Compilation : "
        f"{result['compilation']:.4f}"
    )

    print(
        f"Correctness : "
        f"{result['correctness']:.4f}"
    )

    print(
        f"Efficiency  : "
        f"{result['efficiency']:.4f}"
    )

    print(
        f"Fused Reward: "
        f"{result['reward']:.4f}"
    )


# ======================================================
# SUMMARY
# ======================================================

print()
print()
print("=" * 70)
print("REWARD SUMMARY")
print("=" * 70)

print(
    f"{'Candidate':<25}"
    f"{'Compile':>10}"
    f"{'Correct':>10}"
    f"{'Efficiency':>12}"
    f"{'Reward':>10}"
)

print("-" * 70)


for result in results:

    print(
        f"{result['name']:<25}"
        f"{result['compilation']:>10.4f}"
        f"{result['correctness']:>10.4f}"
        f"{result['efficiency']:>12.4f}"
        f"{result['reward']:>10.4f}"
    )


print("=" * 70)


# ======================================================
# BASIC SANITY CHECKS
# ======================================================

reference = next(
    r for r in results
    if r["name"] == "REFERENCE SOLUTION"
)

empty = next(
    r for r in results
    if r["name"] == "EMPTY CODE"
)

invalid = next(
    r for r in results
    if r["name"] == "INVALID CODE"
)

wrong = next(
    r for r in results
    if r["name"] == "WRONG SOLUTION"
)


print()
print("SANITY CHECKS")
print("-" * 70)


# ------------------------------------------------------
# Reference solution should be fully correct
# ------------------------------------------------------

if reference["correctness"] >= 0.999:

    print("✓ Reference solution is fully correct.")

else:

    print(
        "⚠ WARNING: Reference solution is NOT fully correct."
    )


# ------------------------------------------------------
# Empty code should receive zero reward
# ------------------------------------------------------

if empty["reward"] == 0.0:

    print("✓ Empty code receives zero reward.")

else:

    print(
        "⚠ WARNING: Empty code received a non-zero reward."
    )


# ------------------------------------------------------
# Invalid code should receive zero compilation reward
# ------------------------------------------------------

if invalid["compilation"] == 0.0:

    print("✓ Invalid code fails compilation reward.")

else:

    print(
        "⚠ WARNING: Invalid code received compilation reward."
    )


# ------------------------------------------------------
# Incorrect programs should receive no efficiency reward
# ------------------------------------------------------

if (
    wrong["correctness"] < 0.999
    and wrong["efficiency"] == 0.0
):

    print(
        "✓ Incorrect solution receives zero efficiency reward."
    )

else:

    print(
        "⚠ WARNING: Incorrect solution received efficiency reward."
    )


# ------------------------------------------------------
# Reference should outrank wrong solution
# ------------------------------------------------------

if reference["reward"] > wrong["reward"]:

    print(
        "✓ Correct solution receives higher reward than wrong solution."
    )

else:

    print(
        "⚠ WARNING: Reward hierarchy is incorrect."
    )


print()
print("=" * 70)
print("REWARD PIPELINE DIAGNOSTIC COMPLETE")
print("=" * 70)