"""
correctness_reward.py

Correctness reward for CodeAlchemist.

Reward is the fraction of APPS test cases
passed by the generated program.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from configs.reward_config import REWARD_CONFIG


def correctness_reward(
    code: str,
    input_output: dict,
    timeout: int | None = None
) -> float:
    """
    Evaluate generated code against APPS test cases.

    Parameters
    ----------
    code : str
        Generated Python solution.

    input_output : dict
        APPS input/output dictionary.

    timeout : int | None
        Timeout per test case.

    Returns
    -------
    float
        Fraction of test cases passed.
    """

    if not code or not code.strip():
        return 0.0

    if not isinstance(input_output, dict):
        return 0.0

    inputs = input_output.get(
        "inputs",
        []
    )

    expected_outputs = input_output.get(
        "outputs",
        []
    )

    if not inputs or not expected_outputs:
        return 0.0

    if timeout is None:
        timeout = REWARD_CONFIG.EXECUTION_TIMEOUT

    total_cases = min(
        len(inputs),
        len(expected_outputs)
    )

    if total_cases == 0:
        return 0.0

    passed = 0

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

        for test_input, expected in zip(
            inputs[:total_cases],
            expected_outputs[:total_cases]
        ):

            try:

                result = subprocess.run(
                    ["python", str(temp_file)],
                    input=str(test_input),
                    capture_output=True,
                    text=True,
                    timeout=timeout
                )

            except subprocess.TimeoutExpired:

                continue

            except Exception:

                continue

            if result.returncode != 0:
                continue

            actual = result.stdout.strip()
            expected = str(expected).strip()


            # Normalize whitespace while preserving actual output content.
            
            actual_normalized = " ".join(actual.split())
            expected_normalized = " ".join(expected.split())

            if actual_normalized == expected_normalized:
                passed += 1

        reward = passed / total_cases

        return max(
            REWARD_CONFIG.CORRECTNESS_MIN,
            min(
                REWARD_CONFIG.CORRECTNESS_MAX,
                reward
            )
        )

    finally:

        if temp_file is not None:

            try:
                temp_file.unlink(
                    missing_ok=True
                )
            except Exception:
                pass