"""
efficiency_reward.py

Execution efficiency reward for CodeAlchemist.

Implements the efficiency reward used in the
DC-GRPO base paper.

Base paper formula:

    R_efficiency =
        1 - (eff - eff_min) / (eff_max - eff_min)

where:

    eff = total execution time across ALL test cases

For a candidate that is not fully correct:

    eff = infinity

Before normalization, infinity is replaced by the
maximum finite execution time in the group.

Therefore:

    Fastest candidate -> reward 1.0
    Slowest candidate -> reward 0.0
    Incorrect candidate -> reward 0.0
"""

from __future__ import annotations

import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from configs.reward_config import REWARD_CONFIG


# ============================================================
# Execute one test case
# ============================================================

def _execute_test_case(
    code: str,
    input_data: str,
    timeout: int
) -> tuple[bool, float]:
    """
    Execute generated code on one test case.

    Returns:
        (success, execution_time)
    """

    if not code or not code.strip():
        return False, float("inf")

    temp_file = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".py",
            delete=False,
            encoding="utf-8"
        ) as f:

            f.write(code)
            temp_file = Path(f.name)

        start_time = time.perf_counter()

        result = subprocess.run(
            ["python", str(temp_file)],
            input=str(input_data),
            capture_output=True,
            text=True,
            timeout=timeout
        )

        elapsed = time.perf_counter() - start_time

        if result.returncode != 0:
            return False, float("inf")

        return True, elapsed

    except subprocess.TimeoutExpired:

        return False, float("inf")

    except Exception:

        return False, float("inf")

    finally:

        if temp_file is not None:

            try:
                temp_file.unlink(missing_ok=True)
            except Exception:
                pass


# ============================================================
# Calculate total execution time for ONE candidate
# ============================================================

def calculate_total_execution_time(
    code: str,
    input_output: dict[str, Any],
    timeout: int | None = None
) -> float:
    """
    Calculate total execution time across ALL test cases.

    Fully executable candidate:
        total time = sum of execution times

    Runtime error / timeout:
        infinity
    """

    if timeout is None:
        timeout = REWARD_CONFIG.EXECUTION_TIMEOUT

    if not isinstance(input_output, dict):
        return float("inf")

    inputs = input_output.get("inputs", [])
    outputs = input_output.get("outputs", [])

    total_cases = min(
        len(inputs),
        len(outputs)
    )

    if total_cases == 0:
        return float("inf")

    total_time = 0.0

    for test_input in inputs[:total_cases]:

        success, elapsed = _execute_test_case(
            code=code,
            input_data=test_input,
            timeout=timeout
        )

        if not success:
            return float("inf")

        total_time += elapsed

    return total_time


# ============================================================
# Calculate efficiency rewards for the whole GRPO group
# ============================================================

def calculate_efficiency_rewards(
    candidates: list[str],
    correctness_rewards: list[float],
    input_output: dict[str, Any],
    timeout: int | None = None
) -> list[float]:
    """
    Calculate group-relative efficiency rewards.

    Base-paper formula:

        R_eff =
            1 - (eff - eff_min) / (eff_max - eff_min)

    Efficiency is calculated over ALL test cases.
    """

    if timeout is None:
        timeout = REWARD_CONFIG.EXECUTION_TIMEOUT

    if not candidates:
        return []

    if len(candidates) != len(correctness_rewards):
        raise ValueError(
            "Number of candidates must match "
            "number of correctness rewards."
        )

    execution_times: list[float] = []

    # --------------------------------------------------------
    # Calculate total execution time for every candidate
    # --------------------------------------------------------

    for code, correctness in zip(
        candidates,
        correctness_rewards
    ):

        # Only fully correct candidates receive
        # a meaningful efficiency value.

        if correctness < 0.999999:

            execution_times.append(float("inf"))
            continue

        total_time = calculate_total_execution_time(
            code=code,
            input_output=input_output,
            timeout=timeout
        )

        execution_times.append(total_time)

    # --------------------------------------------------------
    # Find finite execution times
    # --------------------------------------------------------

    finite_times = [
        t
        for t in execution_times
        if t != float("inf")
    ]

    # No correct candidate in the group.
    # Therefore there is no meaningful efficiency comparison.

    if not finite_times:

        return [
            REWARD_CONFIG.EFFICIENCY_MIN
            for _ in candidates
        ]

    # --------------------------------------------------------
    # Replace infinity with maximum finite execution time
    # --------------------------------------------------------

    max_finite_time = max(finite_times)

    normalized_times = [
        max_finite_time if t == float("inf") else t
        for t in execution_times
    ]

    # --------------------------------------------------------
    # Find fastest and slowest
    # --------------------------------------------------------

    eff_min = min(normalized_times)
    eff_max = max(normalized_times)

    # --------------------------------------------------------
    # All candidates have identical execution time
    # --------------------------------------------------------

    if abs(eff_max - eff_min) < 1e-12:

        rewards = []

        for correctness in correctness_rewards:

            if correctness >= 0.999999:

                rewards.append(
                    REWARD_CONFIG.EFFICIENCY_MAX
                )

            else:

                rewards.append(
                    REWARD_CONFIG.EFFICIENCY_MIN
                )

        return rewards

    # --------------------------------------------------------
    # Base-paper efficiency formula
    #
    # R_eff =
    #
    # 1 - (eff - eff_min)
    #       ----------------
    #       eff_max - eff_min
    # --------------------------------------------------------

    rewards: list[float] = []

    for execution_time in normalized_times:

        reward = (
            1.0
            - (
                (execution_time - eff_min)
                / (eff_max - eff_min)
            )
        )

        reward = max(
            REWARD_CONFIG.EFFICIENCY_MIN,
            min(
                REWARD_CONFIG.EFFICIENCY_MAX,
                reward
            )
        )

        rewards.append(reward)

    return rewards