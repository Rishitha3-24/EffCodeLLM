"""
prompt_builder.py

Builds prompts for CodeAlchemist.

Supports:
    - Qwen2.5-Coder
    - DeepSeek-Coder
    - Llama

Uses a shared prompt-building path for SFT and inference.

Author: CodeAlchemist
"""

from __future__ import annotations

import html
import re
from typing import Any, Dict, Optional


class PromptBuilder:
    """Build structured prompts for code generation."""

    def __init__(self, tokenizer=None):

        self.tokenizer = tokenizer

        self.system_prompt = (
            "You are an expert Python competitive programmer. "
            "Solve programming problems by producing a complete, "
            "correct, and executable Python 3 solution. "
            "Follow the problem statement and required input/output "
            "format exactly. Prioritize correctness, then efficiency."
        )

    # --------------------------------------------------------
    # Clean text fields
    # --------------------------------------------------------

    @staticmethod
    def _clean_text(value: Any) -> str:
        """
        Normalize basic HTML entities and whitespace.

        Preserve meaningful punctuation, newlines, and code.
        """

        if value is None:
            return ""

        text = html.unescape(str(value))

        # Normalize Windows and old Mac line endings.
        text = text.replace("\r\n", "\n").replace("\r", "\n")

        # Remove trailing whitespace from each line.
        lines = [line.rstrip() for line in text.split("\n")]

        text = "\n".join(lines).strip()

        return text

    # --------------------------------------------------------
    # Build the user portion of the prompt
    # --------------------------------------------------------

    def _build_user_prompt(
        self,
        sample: Dict[str, Any],
    ) -> str:

        question = self._clean_text(sample.get("question"))

        if not question:
            raise ValueError(
                "The sample has an empty problem statement."
            )

        starter = self._clean_text(
            sample.get("starter_code")
        )

        metadata = sample.get("metadata", {})

        difficulty = "unknown"

        if isinstance(metadata, dict):
            difficulty = self._clean_text(
                metadata.get("difficulty", "unknown")
            ) or "unknown"

        if starter:
            starter_section = (
                "Starter code is provided below. "
                "Preserve required function names and signatures. "
                "Complete or extend the code as required by the "
                "problem. Follow the expected execution interface.\n\n"
                f"{starter}"
            )
        else:
            starter_section = (
                "No starter code is provided. "
                "Write a complete Python 3 program that reads from "
                "standard input and writes the required result "
                "to standard output."
            )

        return f"""
Problem difficulty: {difficulty}

PROBLEM STATEMENT
{question}

STARTER CODE
{starter_section}

REQUIREMENTS
1. Solve the stated problem, rather than merely reproducing examples.
2. Follow the specified input and output formats exactly.
3. Respect the constraints and account for relevant edge cases.
4. Choose an algorithm appropriate for the input constraints.
5. Produce complete, executable Python 3 code.
6. Preserve required function signatures when applicable.
7. Do not invent input formats or assume unspecified constraints.
8. Do not hardcode answers for example inputs.
9. Do not include Markdown code fences or explanatory prose.
10. Return only the final Python source code.
""".strip()

    # --------------------------------------------------------
    # Build the full prompt
    # --------------------------------------------------------

    def build_prompt(
        self,
        sample: Dict[str, Any],
    ) -> str:

        user_prompt = self._build_user_prompt(sample)

        # Use the tokenizer's chat template if supported.
        if (
            self.tokenizer is not None
            and getattr(self.tokenizer, "chat_template", None)
        ):
            messages = [
                {
                    "role": "system",
                    "content": self.system_prompt,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ]

            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

        # Fallback for tokenizers without a chat template.
        return (
            f"### SYSTEM\n{self.system_prompt}\n\n"
            f"### USER\n{user_prompt}\n\n"
            "### ASSISTANT\n"
        )

    # --------------------------------------------------------
    # Prompt + Target (for SFT)
    # --------------------------------------------------------

    def build_training_sample(
        self,
        sample: Dict[str, Any],
    ) -> Dict[str, str]:

        prompt = self.build_prompt(sample)

        solutions = sample.get("solution")

        if isinstance(solutions, list):

            solutions = [
                self._clean_text(solution)
                for solution in solutions
                if solution is not None
                and self._clean_text(solution)
            ]

            if not solutions:
                raise ValueError(
                    "No valid solution found for sample."
                )

            response = solutions[0]

        elif isinstance(solutions, str):

            response = self._clean_text(solutions)

            if not response:
                raise ValueError(
                    "No valid solution found for sample."
                )

        else:

            raise ValueError(
                "Invalid solution format for sample."
            )

        return {
            "prompt": prompt,
            "response": response,
        }

    # --------------------------------------------------------
    # Prompt only (for inference)
    # --------------------------------------------------------

    def build_inference_prompt(
        self,
        sample: Dict[str, Any],
    ) -> str:

        return self.build_prompt(sample)