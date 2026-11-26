"""
pass_at_k.py

CodeAlchemist evaluation:
    pass@1
    pass@5
    eff@1
    eff@5

Safety improvements:
    - hard generation time budget via Hugging Face max_time1
    - saves progress after EVERY completed problem
    - automatically resumes from the saved checkpoint
    - keeps the existing correctness/efficiency definitions
"""

import json
import os
import re
import subprocess
import tempfile
import time
import sys

from peft import PeftModel

sys.path.append(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

from data_pipeline.prompt_builder import PromptBuilder
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "checkpoints/grpo/final"
BASE_MODEL = "Qwen/Qwen2.5-Coder-1.5B"
TEST_PATH = r"data_pipeline\processed\test.json"

# NEW output file so the old evaluation is not overwritten.
OUTPUT_PATH = r"checkpoints\grpo\dc_grpo_pass5_377_resumable.json"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

K = 5

MAX_INPUT_LENGTH = 2048
MAX_NEW_TOKENS = 768

TEMPERATURE = 0.8
TOP_P = 0.95
TOP_K = 50

# Python program execution timeout for correctness/efficiency.
TIMEOUT = 5

# Maximum wall-clock time allowed for ONE model generation.
# Hugging Face will stop generation after this budget.
GENERATION_TIMEOUT = 120

# Automatically continue from OUTPUT_PATH if it exists.
RESUME = True


# ============================================================
# BASIC HELPERS
# ============================================================

def atomic_save_results(
    path,
    model_path,
    test_path,
    total_problems,
    problem_results,
    pass1_count,
    pass5_count,
    eff1_values,
    eff5_values,
    completed_problems,
):
    """
    Save progress after every completed problem.

    A temporary file is written first and then replaced, so a
    Ctrl+C or machine interruption is much less likely to leave
    a half-written JSON file.
    """

    os.makedirs(
        os.path.dirname(path),
        exist_ok=True
    )

    payload = {
        "model": model_path,
        "test_set": test_path,
        "total_problems": total_problems,
        "completed_problems": completed_problems,
        "k": K,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "top_k": TOP_K,
        "max_new_tokens": MAX_NEW_TOKENS,
        "generation_timeout": GENERATION_TIMEOUT,
        "pass@1_count": pass1_count,
        "pass@5_count": pass5_count,
        "eff@1_values": eff1_values,
        "eff@5_values": eff5_values,
        "problem_results": problem_results,
    }

    temp_path = path + ".tmp"

    with open(
        temp_path,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            payload,
            f,
            indent=2
        )

    os.replace(
        temp_path,
        path
    )


def load_resume_state(path):
    """
    Load a previous resumable run.

    Returns None if no usable checkpoint exists.
    """

    if not RESUME or not os.path.exists(path):
        return None

    try:
        with open(
            path,
            "r",
            encoding="utf-8"
        ) as f:
            saved = json.load(f)

        # Only resume if this checkpoint belongs to the same
        # evaluation configuration.
        if saved.get("model") != MODEL_PATH:
            print("Existing checkpoint uses a different model. Starting fresh.")
            return None

        if saved.get("test_set") != TEST_PATH:
            print("Existing checkpoint uses a different test set. Starting fresh.")
            return None

        if saved.get("k") != K:
            print("Existing checkpoint uses a different K. Starting fresh.")
            return None

        problem_results = saved.get(
            "problem_results",
            []
        )

        completed = len(problem_results)

        print("\n" + "=" * 70)
        print("RESUMING PREVIOUS EVALUATION")
        print("=" * 70)
        print(
            f"Completed already : {completed}"
        )
        print(
            f"Remaining         : {len(data) - completed}"
        )
        print(
            f"Checkpoint        : {path}"
        )
        print("=" * 70)

        return {
            "problem_results": problem_results,
            "pass1_count": saved.get(
                "pass@1_count",
                sum(
                    int(x.get("pass@1", False))
                    for x in problem_results
                )
            ),
            "pass5_count": saved.get(
                "pass@5_count",
                sum(
                    int(x.get("pass@5", False))
                    for x in problem_results
                )
            ),
            "eff1_values": saved.get(
                "eff@1_values",
                [
                    x.get("efficiency", [0.0])[0]
                    if x.get("efficiency")
                    else 0.0
                    for x in problem_results
                ]
            ),
            "eff5_values": saved.get(
                "eff@5_values",
                [
                    max(x.get("efficiency", [0.0]))
                    if x.get("efficiency")
                    else 0.0
                    for x in problem_results
                ]
            ),
        }

    except Exception as e:
        print(
            f"Could not load existing checkpoint: {e}"
        )
        print("Starting a fresh evaluation.")
        return None


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("CODEALCHEMIST PASS@K / EFF@K EVALUATION")
print("=" * 70)

print(f"Model       : {MODEL_PATH}")
print(f"Test set    : {TEST_PATH}")
print(f"Device      : {DEVICE}")
print(f"K           : {K}")
print(f"Temperature : {TEMPERATURE}")
print(
    f"Generation timeout : {GENERATION_TIMEOUT}s"
)
print("=" * 70)


with open(
    TEST_PATH,
    "r",
    encoding="utf-8"
) as f:
    data = json.load(f)

print(
    f"\nTest problems available: {len(data)}"
)


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading tokenizer...")

if "sft" in MODEL_PATH.lower():

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL
    )

else:

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH
    )


print("Loading model...")

if "sft" in MODEL_PATH.lower():

    print(
        f"Loading base model: {BASE_MODEL}"
    )

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=(
            torch.float16
            if DEVICE == "cuda"
            else torch.float32
        )
    )

    print(
        f"Loading SFT LoRA adapter: {MODEL_PATH}"
    )

    model = PeftModel.from_pretrained(
        model,
        MODEL_PATH
    )

    model = model.merge_and_unload()

else:

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        dtype=(
            torch.float16
            if DEVICE == "cuda"
            else torch.float32
        )
    )


model.to(DEVICE)
model.eval()

print("✓ Model loaded")


# ============================================================
# CODE EXTRACTION
# ============================================================

def extract_code(text):

    match = re.search(
        r"```(?:python|py)?\s*(.*?)```",
        text,
        re.DOTALL | re.IGNORECASE
    )

    if match:
        return match.group(1).strip()

    return text.strip()


# ============================================================
# GENERATE ONE CANDIDATE
# ============================================================

def generate_candidate(prompt):

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_INPUT_LENGTH
    )

    input_ids = inputs[
        "input_ids"
    ].to(DEVICE)

    attention_mask = inputs[
        "attention_mask"
    ].to(DEVICE)

    start = time.perf_counter()

    with torch.no_grad():

        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,

            max_new_tokens=MAX_NEW_TOKENS,

            # IMPORTANT:
            # Hugging Face stops generation after this
            # wall-clock budget. It may finish the current
            # generation step first.
            max_time=GENERATION_TIMEOUT,

            do_sample=True,

            temperature=TEMPERATURE,
            top_p=TOP_P,
            top_k=TOP_K,

            pad_token_id=(
                tokenizer.eos_token_id
            )
        )

    elapsed = time.perf_counter() - start

    generated_tokens = output[
        0,
        input_ids.shape[1]:
    ]

    text = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )

    code = extract_code(text)

    return code, elapsed


# ============================================================
# EVALUATE CORRECTNESS
# ============================================================

def evaluate_correctness(
    code,
    input_output
):

    if not code or not code.strip():
        return 0.0, False

    if not isinstance(
        input_output,
        dict
    ):
        return 0.0, False

    inputs = input_output.get(
        "inputs",
        []
    )

    expected_outputs = input_output.get(
        "outputs",
        []
    )

    total_cases = min(
        len(inputs),
        len(expected_outputs)
    )

    if total_cases == 0:
        return 0.0, False

    temp_file = None
    passed = 0

    try:

        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".py",
            delete=False,
            encoding="utf-8"
        ) as f:

            f.write(code)
            temp_file = f.name

        for test_input, expected in zip(
            inputs[:total_cases],
            expected_outputs[:total_cases]
        ):

            try:

                result = subprocess.run(
                    [
                        "python",
                        temp_file
                    ],
                    input=str(test_input),
                    capture_output=True,
                    text=True,
                    timeout=TIMEOUT
                )

            except Exception:
                continue

            if result.returncode != 0:
                continue

            actual = result.stdout.strip()
            expected = str(expected).strip()

            actual_normalized = " ".join(
                actual.split()
            )

            expected_normalized = " ".join(
                expected.split()
            )

            if actual_normalized == expected_normalized:
                passed += 1

        correctness = (
            passed / total_cases
        )

        passed_all = (
            passed == total_cases
        )

        return correctness, passed_all

    finally:

        if temp_file is not None:

            try:
                os.remove(temp_file)
            except Exception:
                pass


# ============================================================
# EVALUATE EFFICIENCY
# ============================================================

def evaluate_efficiency(
    code,
    input_data
):

    if not code or not code.strip():
        return 0.0

    temp_file = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".py",
            delete=False,
            encoding="utf-8"
        ) as f:

            f.write(code)
            temp_file = f.name

        start = time.perf_counter()

        result = subprocess.run(
            [
                "python",
                temp_file
            ],
            input=str(input_data),
            capture_output=True,
            text=True,
            timeout=TIMEOUT
        )

        elapsed = (
            time.perf_counter()
            - start
        )

        if result.returncode != 0:
            return 0.0

        efficiency = (
            1.0
            /
            (
                1.0
                +
                10.0 * elapsed
            )
        )

        return max(
            0.0,
            min(
                1.0,
                efficiency
            )
        )

    except Exception:
        return 0.0

    finally:

        if temp_file is not None:

            try:
                os.remove(temp_file)
            except Exception:
                pass


# ============================================================
# EFFICIENCY OF A SUCCESSFUL SOLUTION
# ============================================================

def calculate_solution_efficiency(
    code,
    input_output
):

    inputs = input_output.get(
        "inputs",
        []
    )

    if not inputs:
        return 0.0

    scores = []

    for test_input in inputs:

        score = evaluate_efficiency(
            code,
            test_input
        )

        scores.append(score)

    if not scores:
        return 0.0

    return (
        sum(scores)
        /
        len(scores)
    )


# ============================================================
# MAIN EVALUATION
# ============================================================

prompt_builder = PromptBuilder()

total_problems = len(data)

pass1_count = 0
pass5_count = 0

eff1_values = []
eff5_values = []

problem_results = []


# ------------------------------------------------------------
# RESUME
# ------------------------------------------------------------

resume_state = load_resume_state(
    OUTPUT_PATH
)

if resume_state is not None:

    problem_results = resume_state[
        "problem_results"
    ]

    pass1_count = resume_state[
        "pass1_count"
    ]

    pass5_count = resume_state[
        "pass5_count"
    ]

    eff1_values = resume_state[
        "eff1_values"
    ]

    eff5_values = resume_state[
        "eff5_values"
    ]

start_problem = len(problem_results)

if start_problem >= total_problems:

    print(
        "\nAll problems are already evaluated."
    )

else:

    print(
        f"\nStarting from problem "
        f"{start_problem + 1}/{total_problems}"
    )


# ============================================================
# PROBLEM LOOP
# ============================================================

try:

    for problem_index in range(
        start_problem,
        total_problems
    ):

        item = data[problem_index]

        print("\n" + "=" * 70)

        print(
            f"PROBLEM "
            f"{problem_index + 1}/{total_problems}"
        )

        print("=" * 70)

        prompt = (
            prompt_builder
            .build_inference_prompt(item)
        )

        input_output = item[
            "input_output"
        ]

        candidates = []
        correctness_values = []
        passed_values = []
        efficiency_values = []


        # ----------------------------------------------------
        # Generate K candidates
        # ----------------------------------------------------

        for candidate_index in range(K):

            print(
                f"Generating candidate "
                f"{candidate_index + 1}/{K}..."
            )

            try:

                code, generation_time = (
                    generate_candidate(prompt)
                )

                print(
                    f"  Generation time: "
                    f"{generation_time:.1f}s"
                )

            except Exception as e:

                print(
                    f"  Generation failed: {e}"
                )

                code = ""


            candidates.append(code)


            # ------------------------------------------------
            # Correctness
            # ------------------------------------------------

            correctness, passed_all = (
                evaluate_correctness(
                    code,
                    input_output
                )
            )

            correctness_values.append(
                correctness
            )

            passed_values.append(
                passed_all
            )


            # ------------------------------------------------
            # Efficiency
            # ------------------------------------------------

            if passed_all:

                efficiency = (
                    calculate_solution_efficiency(
                        code,
                        input_output
                    )
                )

            else:

                efficiency = 0.0


            efficiency_values.append(
                efficiency
            )


            print(
                f"  Candidate "
                f"{candidate_index + 1}: "
                f"correct={correctness:.4f} | "
                f"passed_all={passed_all} | "
                f"efficiency={efficiency:.4f}"
            )


        # ====================================================
        # PASS@1
        # ====================================================

        pass1 = passed_values[0]

        if pass1:

            pass1_count += 1
            eff1_values.append(
                efficiency_values[0]
            )

        else:

            eff1_values.append(0.0)


        # ====================================================
        # PASS@5
        # ====================================================

        pass5 = any(
            passed_values
        )

        if pass5:
            pass5_count += 1


        # ====================================================
        # EFF@5
        # ====================================================

        successful_efficiencies = [
            efficiency_values[i]
            for i in range(K)
            if passed_values[i]
        ]

        if successful_efficiencies:

            eff5 = max(
                successful_efficiencies
            )

        else:

            eff5 = 0.0


        eff5_values.append(
            eff5
        )


        # ====================================================
        # STORE RESULT
        # ====================================================

        problem_results.append({

            "problem_id":
                item.get(
                    "problem_id"
                ),

            "pass@1":
                bool(pass1),

            "pass@5":
                bool(pass5),

            "correctness":
                correctness_values,

            "efficiency":
                efficiency_values,

            "successful_candidates":
                sum(passed_values)

        })


        print(
            "\nResult:"
        )

        print(
            f"  pass@1 = {int(pass1)}"
        )

        print(
            f"  pass@5 = {int(pass5)}"
        )

        print(
            f"  eff@1  = "
            f"{efficiency_values[0]:.4f}"
        )

        print(
            f"  eff@5  = "
            f"{eff5:.4f}"
        )


        # ====================================================
        # SAVE AFTER EVERY PROBLEM
        # ====================================================

        atomic_save_results(
            OUTPUT_PATH,
            MODEL_PATH,
            TEST_PATH,
            total_problems,
            problem_results,
            pass1_count,
            pass5_count,
            eff1_values,
            eff5_values,
            problem_index + 1,
        )

        print(
            f"  ✓ Progress saved: "
            f"{problem_index + 1}/{total_problems}"
        )


except KeyboardInterrupt:

    print("\n\n" + "=" * 70)
    print("EVALUATION INTERRUPTED")
    print("=" * 70)

    print(
        f"Progress saved through "
        f"problem {len(problem_results)}/{total_problems}"
    )

    print(
        f"Resume file: {OUTPUT_PATH}"
    )

    print(
        "\nRun the same command again to resume."
    )

    raise SystemExit(0)


# ============================================================
# FINAL METRICS
# ============================================================

pass_at_1 = (
    pass1_count
    /
    total_problems
)

pass_at_5 = (
    pass5_count
    /
    total_problems
)

eff_at_1 = (
    sum(eff1_values)
    /
    total_problems
)

eff_at_5 = (
    sum(eff5_values)
    /
    total_problems
)


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n\n")
print("=" * 70)
print("FINAL CODEALCHEMIST EVALUATION")
print("=" * 70)

print(
    f"Problems evaluated : "
    f"{total_problems}"
)

print(
    f"Samples per problem: "
    f"{K}"
)

print(
    f"Temperature        : "
    f"{TEMPERATURE}"
)

print()

print(
    f"pass@1 : "
    f"{pass_at_1:.4f} "
    f"({pass_at_1 * 100:.2f}%)"
)

print(
    f"pass@5 : "
    f"{pass_at_5:.4f} "
    f"({pass_at_5 * 100:.2f}%)"
)

print()

print(
    f"eff@1  : "
    f"{eff_at_1:.4f}"
)

print(
    f"eff@5  : "
    f"{eff_at_5:.4f}"
)

print("=" * 70)


# ============================================================
# SAVE FINAL RESULTS
# ============================================================

atomic_save_results(
    OUTPUT_PATH,
    MODEL_PATH,
    TEST_PATH,
    total_problems,
    problem_results,
    pass1_count,
    pass5_count,
    eff1_values,
    eff5_values,
    total_problems,
)

print(
    "\nResults saved to:"
)

print(
    OUTPUT_PATH
)