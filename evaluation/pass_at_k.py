"""
pass_at_k.py — CodeAlchemist evaluation on 377 held-out problems.

Metrics: Pass@1, Pass@5, Eff@1, Eff@5, average candidate correctness.

Resume behavior:
- Starts from the existing 100-problem JSON.
- If a 377-problem output already exists, resumes from that instead.
- Saves after every completed problem.
- Recomputes final metrics from all 377 saved problem results.
"""

import json
import os
import re
import subprocess
import tempfile
import time
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_pipeline.prompt_builder import PromptBuilder


# ============================================================
# CONFIGURATION
# ============================================================

BASE_MODEL = "Qwen/Qwen2.5-Coder-1.5B"
MODEL_TYPE = "grpo"  # "base", "sft", or "grpo"

MODEL_PATHS = {
    "base": BASE_MODEL,
    "sft": "checkpoints/sft/epoch_2",
    "grpo": "checkpoints/grpo/final",
}

if MODEL_TYPE not in MODEL_PATHS:
    raise ValueError(
        f"Invalid MODEL_TYPE={MODEL_TYPE!r}. Choose 'base', 'sft', or 'grpo'."
    )

MODEL_PATH = MODEL_PATHS[MODEL_TYPE]

# All paths are resolved relative to the project root.
TEST_PATH = PROJECT_ROOT / "data_pipeline" / "processed" / "test.json"

# This should be your already-completed first-100 evaluation.
RESUME_PATH = (
    PROJECT_ROOT / "checkpoints" / "grpo"
    / f"{MODEL_TYPE}_100_problem_eval.json"
)

# This file stores the continuing and final 377-problem evaluation.
OUTPUT_PATH = (
    PROJECT_ROOT / "checkpoints" / "grpo"
    / f"{MODEL_TYPE}_377_problem_eval.json"
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TOTAL_PROBLEMS = 377
K = 5

MAX_INPUT_LENGTH = 2048
MAX_NEW_TOKENS = 1024

TEMPERATURE = 0.7
TOP_P = 0.95
TOP_K = 50

TIMEOUT = 5


# ============================================================
# METADATA AND CHECKPOINT HELPERS
# ============================================================

def build_metadata():
    """Return settings that must match the previous evaluation."""
    return {
        "model_type": MODEL_TYPE,
        "model": MODEL_PATH,
        "base_model": BASE_MODEL,
        "test_set": str(TEST_PATH),
        "k": K,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "top_k": TOP_K,
        "max_input_length": MAX_INPUT_LENGTH,
        "max_new_tokens": MAX_NEW_TOKENS,
        "timeout_seconds_per_test_case": TIMEOUT,
    }


def save_results(path: Path, results: list, final_metrics=None):
    """Atomically save progress after each completed problem."""
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = build_metadata()
    payload.update({
        "total_problems": TOTAL_PROBLEMS,
        "completed_problems": len(results),
        "evaluation_complete": len(results) == TOTAL_PROBLEMS,
        "problem_results": results,
    })

    if final_metrics is not None:
        payload.update(final_metrics)

    temp_path = path.with_suffix(path.suffix + ".tmp")
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())

    os.replace(temp_path, path)


def load_previous_results():
    """
    Prefer the 377 output if it exists (for resuming an interrupted run).
    Otherwise, load the original 100-problem evaluation.
    """
    if OUTPUT_PATH.is_file():
        source_path = OUTPUT_PATH
    elif RESUME_PATH.is_file():
        source_path = RESUME_PATH
    else:
        raise FileNotFoundError(
            "Could not find an evaluation JSON to resume from.\n"
            f"Looked for:\n  {OUTPUT_PATH}\n  {RESUME_PATH}\n"
            "Update RESUME_PATH to the location of your existing 100-result file."
        )

    print(f"\nLoading previous results from: {source_path}")
    with open(source_path, "r", encoding="utf-8") as f:
        previous = json.load(f)

    if not isinstance(previous, dict):
        raise TypeError("Previous evaluation JSON must contain an object.")

    current = build_metadata()

    # Check settings that affect the generated/evaluated results.
    for key in (
        "model_type",
        "model",
        "base_model",
        "k",
        "temperature",
        "top_p",
        "top_k",
        "max_new_tokens",
        "timeout_seconds_per_test_case",
    ):
        if previous.get(key) != current[key]:
            raise ValueError(
                f"Cannot resume because {key!r} differs: "
                f"saved={previous.get(key)!r}, current={current[key]!r}."
            )

    old_test_set = previous.get("test_set")
    if old_test_set and Path(old_test_set).name.lower() != TEST_PATH.name.lower():
        raise ValueError(
            "Previous results appear to use a different test JSON: "
            f"{old_test_set!r}"
        )

    results = previous.get("problem_results")
    if not isinstance(results, list):
        raise ValueError("Previous JSON has no valid 'problem_results' list.")

    if len(results) > TOTAL_PROBLEMS:
        raise ValueError(
            f"Previous file contains {len(results)} results; maximum is "
            f"{TOTAL_PROBLEMS}."
        )

    # Confirm results are sequential and each has K candidate records.
    for index, result in enumerate(results):
        if result.get("problem_index") != index:
            raise ValueError(
                f"Non-sequential previous results: expected index {index}, "
                f"found {result.get('problem_index')!r}."
            )

        required = (
            "problem_id", "pass@1", "pass@5",
            "correctness", "passed_all", "efficiency",
        )
        for key in required:
            if key not in result:
                raise ValueError(
                    f"Saved result {index} is missing required field {key!r}."
                )

        for key in ("correctness", "passed_all", "efficiency"):
            if not isinstance(result[key], list) or len(result[key]) != K:
                raise ValueError(
                    f"Saved result {index} must contain exactly {K} values "
                    f"in {key!r}."
                )

    if len(results) < 100 and source_path == RESUME_PATH:
        raise ValueError(
            f"Expected at least 100 previous results, "
            f"but found only {len(results)}."
        )

    completed = previous.get("completed_problems")

    if completed is not None and len(results) != completed:
        raise ValueError(
            "The completed_problems count does not match "
            "the number of saved problem_results."
        )

    return results, source_path

# ============================================================
# LOAD DATASET
# ============================================================

print("=" * 70)
print("CODEALCHEMIST PASS@K / EFF@K EVALUATION")
print("=" * 70)
print(f"Model type  : {MODEL_TYPE}")
print(f"Model path  : {MODEL_PATH}")
print(f"Test set    : {TEST_PATH}")
print(f"Device      : {DEVICE}")
print(f"Problems    : {TOTAL_PROBLEMS}")
print(f"K           : {K}")
print(f"Temperature : {TEMPERATURE}")
print("=" * 70)

if not TEST_PATH.is_file():
    raise FileNotFoundError(
        f"Test dataset not found:\n{TEST_PATH}\n"
        "Check the project folder structure and TEST_PATH."
    )

with open(TEST_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

if not isinstance(data, list):
    raise TypeError(
        f"Expected test JSON to contain a list, got {type(data).__name__}."
    )

print(f"\nTest problems available: {len(data)}")

if len(data) < TOTAL_PROBLEMS:
    raise ValueError(
        f"Expected at least {TOTAL_PROBLEMS} test problems, "
        f"but found {len(data)}."
    )

# Exactly the first 377 problems, preserving the dataset's original order.
data = data[:TOTAL_PROBLEMS]
print(f"Problems selected: {len(data)}")


# ============================================================
# LOAD AND VALIDATE PREVIOUS RESULTS
# ============================================================

problem_results, resume_source = load_previous_results()

for index, result in enumerate(problem_results):
    expected_id = data[index].get("problem_id", index)
    if result.get("problem_id") != expected_id:
        raise ValueError(
            f"Dataset mismatch at problem index {index}: "
            f"saved problem_id={result.get('problem_id')!r}, "
            f"current problem_id={expected_id!r}. "
            "Do not combine results from a different or reordered dataset."
        )

START_INDEX = len(problem_results)

print(f"Previously completed: {START_INDEX}")
print(f"Remaining: {TOTAL_PROBLEMS - START_INDEX}")

if START_INDEX == TOTAL_PROBLEMS:
    print("All 377 problems are already evaluated; only final metrics will be recomputed.")


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token

print("\nLoading base model...")
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
)

if MODEL_TYPE in ("sft", "grpo"):
    adapter_path = PROJECT_ROOT / MODEL_PATH

    if not adapter_path.is_dir():
        raise FileNotFoundError(f"Adapter directory not found: {adapter_path}")

    if not (adapter_path / "adapter_config.json").is_file():
        raise FileNotFoundError(
            f"adapter_config.json not found in {adapter_path}. "
            "This does not appear to be a saved LoRA adapter."
        )

    print(f"Loading {MODEL_TYPE.upper()} LoRA adapter: {adapter_path}")
    model = PeftModel.from_pretrained(model, str(adapter_path))
    model = model.merge_and_unload()

model.to(DEVICE)
model.eval()
print("Model loaded successfully.")


# ============================================================
# CODE EXTRACTION
# ============================================================

def extract_code(text: str) -> str:
    """Extract code from a Markdown code fence, or return plain text."""
    match = re.search(
        r"```(?:python|py)?\s*\n?(.*?)```",
        text,
        re.DOTALL | re.IGNORECASE,
    )
    if match:
        return match.group(1).strip()
    return text.strip()


# ============================================================
# GENERATE ONE CANDIDATE
# ============================================================

def generate_candidate(prompt: str) -> str:
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_INPUT_LENGTH,
    )

    input_ids = inputs["input_ids"].to(DEVICE)
    attention_mask = inputs["attention_mask"].to(DEVICE)

    generation_kwargs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": True,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "top_k": TOP_K,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }

    with torch.no_grad():
        output = model.generate(**generation_kwargs)

    generated_tokens = output[0, input_ids.shape[1]:]
    generated_text = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True,
    )
    return extract_code(generated_text)


# ============================================================
# EVALUATE CORRECTNESS
# ============================================================

def evaluate_correctness(
    code: str,
    input_output: dict,
    return_details: bool = False,
):
    """
    Run generated Python against every supplied test case.

    Returns (correctness, passed_all), or with return_details=True:
    (correctness, passed_all, details).
    """
    details = {
        "status": "ERROR",
        "error": None,
        "passed_cases": 0,
        "total_cases": 0,
        "correctness": 0.0,
        "passed_all": False,
        "test_results": [],
    }

    def finish(correctness, passed_all):
        details["correctness"] = correctness
        details["passed_all"] = passed_all
        if return_details:
            return correctness, passed_all, details
        return correctness, passed_all

    if not isinstance(code, str) or not code.strip():
        details["error"] = "Generated code is empty."
        return finish(0.0, False)

    if not isinstance(input_output, dict):
        details["error"] = (
            "input_output must be a dictionary, received "
            f"{type(input_output).__name__}."
        )
        return finish(0.0, False)

    inputs = input_output.get("inputs")
    outputs = input_output.get("outputs")

    if not isinstance(inputs, list):
        details["error"] = "input_output['inputs'] must be a list."
        return finish(0.0, False)

    if not isinstance(outputs, list):
        details["error"] = "input_output['outputs'] must be a list."
        return finish(0.0, False)

    if len(inputs) != len(outputs):
        details["error"] = (
            f"Input/output count mismatch: {len(inputs)} inputs, "
            f"{len(outputs)} outputs."
        )
        details["input_count"] = len(inputs)
        details["output_count"] = len(outputs)
        return finish(0.0, False)

    if not inputs:
        details["error"] = "No test cases are available."
        return finish(0.0, False)

    details["total_cases"] = len(inputs)
    temp_file = None
    passed = 0

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".py",
            delete=False,
            encoding="utf-8",
            newline="\n",
        ) as f:
            f.write(code)
            temp_file = f.name

        for index, (test_input, expected_output) in enumerate(
            zip(inputs, outputs),
            start=1,
        ):
            test_result = {
                "test_case": index,
                "status": "FAIL",
                "input": repr(test_input),
                "expected_output": repr(expected_output),
                "actual_output": "",
                "stderr": "",
                "return_code": None,
                "error": None,
                "execution_time_seconds": None,
            }

            if not isinstance(test_input, str):
                test_result["status"] = "INVALID_INPUT_FORMAT"
                test_result["error"] = "Test input is not a string."
                details["test_results"].append(test_result)
                continue

            if not isinstance(expected_output, str):
                test_result["status"] = "INVALID_OUTPUT_FORMAT"
                test_result["error"] = "Expected output is not a string."
                details["test_results"].append(test_result)
                continue

            start_time = time.perf_counter()

            try:
                completed = subprocess.run(
                    [sys.executable, temp_file],
                    input=test_input,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=TIMEOUT,
                )
                elapsed = time.perf_counter() - start_time

                test_result["execution_time_seconds"] = elapsed
                test_result["actual_output"] = completed.stdout
                test_result["stderr"] = completed.stderr
                test_result["return_code"] = completed.returncode

                if completed.returncode != 0:
                    test_result["status"] = "RUNTIME_ERROR"
                    test_result["error"] = "Nonzero process return code."
                else:
                    actual = " ".join(completed.stdout.split())
                    expected = " ".join(expected_output.split())

                    if actual == expected:
                        test_result["status"] = "PASS"
                        passed += 1
                    else:
                        test_result["status"] = "WRONG_ANSWER"
                        test_result["error"] = (
                            "Actual output differs from expected output."
                        )

            except subprocess.TimeoutExpired as exc:
                test_result["status"] = "TIMEOUT"
                test_result["error"] = (
                    f"Execution exceeded {TIMEOUT} seconds."
                )

                stdout = exc.stdout
                stderr = exc.stderr
                if isinstance(stdout, bytes):
                    stdout = stdout.decode("utf-8", errors="replace")
                if isinstance(stderr, bytes):
                    stderr = stderr.decode("utf-8", errors="replace")
                test_result["actual_output"] = stdout or ""
                test_result["stderr"] = stderr or ""

            except OSError as exc:
                test_result["status"] = "EXECUTION_ERROR"
                test_result["error"] = str(exc)

            except Exception as exc:
                test_result["status"] = "EVALUATOR_ERROR"
                test_result["error"] = repr(exc)

            details["test_results"].append(test_result)

        total_cases = details["total_cases"]
        correctness = passed / total_cases
        passed_all = passed == total_cases

        details["passed_cases"] = passed
        details["status"] = "PASS" if passed_all else "FAIL"
        return finish(correctness, passed_all)

    finally:
        if temp_file is not None:
            try:
                os.remove(temp_file)
            except OSError:
                pass


# ============================================================
# EVALUATE EFFICIENCY
# ============================================================

def evaluate_efficiency(code: str, input_data) -> float:
    """
    Efficiency score = 1 / (1 + 10 * elapsed_seconds).

    Includes Python process startup overhead. Only successful executions
    receive a nonzero score.
    """
    if not isinstance(code, str) or not code.strip():
        return 0.0

    temp_file = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".py",
            delete=False,
            encoding="utf-8",
        ) as f:
            f.write(code)
            temp_file = f.name

        start = time.perf_counter()
        completed = subprocess.run(
            [sys.executable, temp_file],
            input=input_data if isinstance(input_data, str) else str(input_data),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=TIMEOUT,
        )

        elapsed = time.perf_counter() - start

        if completed.returncode != 0:
            return 0.0

        score = 1.0 / (1.0 + 10.0 * elapsed)
        return max(0.0, min(1.0, score))

    except (subprocess.TimeoutExpired, OSError):
        return 0.0

    finally:
        if temp_file is not None:
            try:
                os.remove(temp_file)
            except OSError:
                pass


def calculate_solution_efficiency(code: str, input_output: dict) -> float:
    """Average execution-time score over all supplied inputs."""
    if not isinstance(input_output, dict):
        return 0.0

    inputs = input_output.get("inputs", [])
    if not isinstance(inputs, list) or not inputs:
        return 0.0

    scores = [
        evaluate_efficiency(code, test_input)
        for test_input in inputs
    ]
    return sum(scores) / len(scores) if scores else 0.0


# ============================================================
# MAIN EVALUATION
# ============================================================

prompt_builder = PromptBuilder()

print("\nStarting evaluation...")
print(f"Already completed: {START_INDEX}")
print(f"Remaining: {TOTAL_PROBLEMS - START_INDEX}")

for problem_index in range(START_INDEX, TOTAL_PROBLEMS):
    item = data[problem_index]

    print("\n" + "=" * 70)
    print(f"PROBLEM {problem_index + 1}/{TOTAL_PROBLEMS}")
    print("=" * 70)

    prompt = prompt_builder.build_inference_prompt(item)
    input_output = item.get("input_output", {})

    candidates = []
    correctness_values = []
    passed_values = []
    efficiency_values = []
    candidate_test_details = []

    for candidate_index in range(K):
        print(f"Generating candidate {candidate_index + 1}/{K}...")

        code = generate_candidate(prompt)
        candidates.append(code)

        correctness, passed_all, test_details = evaluate_correctness(
            code,
            input_output,
            return_details=True,
        )

        correctness_values.append(correctness)
        passed_values.append(passed_all)
        candidate_test_details.append(test_details)

        # Only fully correct candidates receive an efficiency score.
        efficiency = (
            calculate_solution_efficiency(code, input_output)
            if passed_all
            else 0.0
        )
        efficiency_values.append(efficiency)

        print(
            f"  Candidate {candidate_index + 1}: "
            f"correctness={correctness:.4f} | "
            f"passed_all={passed_all} | "
            f"efficiency={efficiency:.4f}"
        )

    # Pass@1: candidate 1 passes every test case.
    pass1 = bool(passed_values[0])

    # Pass@5: at least one of the five candidates passes every test case.
    pass5 = any(passed_values)

    # Eff@5: maximum efficiency among completely correct candidates.
    successful_efficiencies = [
        efficiency_values[i]
        for i in range(K)
        if passed_values[i]
    ]
    eff5 = (
        max(successful_efficiencies)
        if successful_efficiencies
        else 0.0
    )

    problem_id = item.get("problem_id", problem_index)

    problem_results.append({
        "problem_index": problem_index,
        "problem_id": problem_id,
        "pass@1": pass1,
        "pass@5": bool(pass5),
        "correctness": correctness_values,
        "passed_all": passed_values,
        "efficiency": efficiency_values,
        "candidate_test_details": candidate_test_details,
        "successful_candidates": sum(passed_values),
        "candidates": candidates,
    })

    # Save after each problem. A crash will not discard completed work.
    save_results(OUTPUT_PATH, problem_results)

    print("\nProblem result:")
    print(f"  pass@1 = {int(pass1)}")
    print(f"  pass@5 = {int(pass5)}")
    print(f"  eff@1  = {efficiency_values[0]:.4f}")
    print(f"  eff@5  = {eff5:.4f}")
    print(f"  Saved progress: {len(problem_results)}/{TOTAL_PROBLEMS}")


# ============================================================
# FINAL METRICS — RECOMPUTED FROM ALL SAVED RESULTS
# ============================================================

if len(problem_results) != TOTAL_PROBLEMS:
    raise RuntimeError(
        f"Only {len(problem_results)}/{TOTAL_PROBLEMS} problems completed. "
        "Progress has been saved; rerun this script to continue."
    )

pass1_count = sum(1 for result in problem_results if result["pass@1"])
pass5_count = sum(1 for result in problem_results if result["pass@5"])

eff1_values = []
eff5_values = []
all_candidate_correctness = []

for result in problem_results:
    passed = result["passed_all"]
    efficiencies = result["efficiency"]

    eff1_values.append(
        efficiencies[0] if passed[0] else 0.0
    )

    successful_efficiencies = [
        efficiencies[i]
        for i in range(K)
        if passed[i]
    ]
    eff5_values.append(
        max(successful_efficiencies)
        if successful_efficiencies
        else 0.0
    )

    all_candidate_correctness.extend(result["correctness"])

pass_at_1 = pass1_count / TOTAL_PROBLEMS
pass_at_5 = pass5_count / TOTAL_PROBLEMS
eff_at_1 = sum(eff1_values) / TOTAL_PROBLEMS
eff_at_5 = sum(eff5_values) / TOTAL_PROBLEMS

average_correctness = (
    sum(all_candidate_correctness) / len(all_candidate_correctness)
    if all_candidate_correctness
    else 0.0
)

final_metrics = {
    "pass@1": pass_at_1,
    "pass@5": pass_at_5,
    "eff@1": eff_at_1,
    "eff@5": eff_at_5,
    "average_candidate_correctness": average_correctness,
}

print("\n\n" + "=" * 70)
print("FINAL CODEALCHEMIST EVALUATION")
print("=" * 70)
print(f"Model type          : {MODEL_TYPE}")
print(f"Model path          : {MODEL_PATH}")
print(f"Problems evaluated  : {TOTAL_PROBLEMS}")
print(f"Samples per problem : {K}")
print(f"Temperature         : {TEMPERATURE}")
print()
print(f"Pass@1 : {pass_at_1:.4f} ({pass_at_1 * 100:.2f}%)")
print(f"Pass@5 : {pass_at_5:.4f} ({pass_at_5 * 100:.2f}%)")
print(f"Eff@1  : {eff_at_1:.4f}")
print(f"Eff@5  : {eff_at_5:.4f}")
print(f"Avg candidate correctness: {average_correctness:.4f}")
print("=" * 70)


# ============================================================
# SAVE FINAL RESULTS
# ============================================================

save_results(OUTPUT_PATH, problem_results, final_metrics=final_metrics)
print(f"\nComplete 377-problem results saved to:\n{OUTPUT_PATH}")
