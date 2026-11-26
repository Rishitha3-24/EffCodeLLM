"""
dataset_validator.py

Validation utilities for the APPS dataset.

A problem is considered usable for SFT only if:
    - question.txt exists and is non-empty
    - solutions.json exists
    - solutions.json contains at least one usable solution
    - input_output.json exists and is valid JSON
    - metadata.json exists and is valid JSON

Problems without usable solutions are ignored.
"""

from __future__ import annotations

from pathlib import Path
import json
import logging
from typing import Tuple


logger = logging.getLogger(__name__)


class DatasetValidator:

    REQUIRED_FILES = [
        "question.txt",
        "solutions.json",
        "input_output.json",
        "metadata.json",
    ]

    OPTIONAL_FILES = [
        "starter_code.py"
    ]

    def __init__(self):

        self.valid = 0
        self.invalid = 0


    # ======================================================
    # Validate Problem
    # ======================================================

    def validate_problem(
        self,
        problem_dir: Path
    ) -> Tuple[bool, str]:

        # --------------------------------------------------
        # Directory
        # --------------------------------------------------

        if not problem_dir.exists():

            self.invalid += 1

            return False, "Directory does not exist."


        # --------------------------------------------------
        # Required files
        # --------------------------------------------------

        for file_name in self.REQUIRED_FILES:

            file_path = problem_dir / file_name

            if not file_path.exists():

                self.invalid += 1

                return False, (
                    f"Missing {file_name}"
                )


        # --------------------------------------------------
        # Question
        # --------------------------------------------------

        try:

            question = (
                problem_dir / "question.txt"
            ).read_text(
                encoding="utf-8"
            ).strip()

        except Exception as e:

            self.invalid += 1

            return False, (
                f"Could not read question: {e}"
            )


        if not question:

            self.invalid += 1

            return False, "Empty question."


        # --------------------------------------------------
        # Solutions
        # --------------------------------------------------

        try:

            with open(
                problem_dir / "solutions.json",
                "r",
                encoding="utf-8"
            ) as f:

                solutions = json.load(f)

        except Exception as e:

            self.invalid += 1

            return False, (
                f"solutions.json invalid: {e}"
            )


        # --------------------------------------------------
        # Check usable solutions
        # --------------------------------------------------

        if isinstance(solutions, list):

            usable_solutions = [

                str(solution).strip()

                for solution in solutions

                if solution is not None

                and str(solution).strip()

            ]

        elif isinstance(solutions, str):

            usable_solutions = (

                [solutions.strip()]

                if solutions.strip()

                else []

            )

        else:

            usable_solutions = []


        if not usable_solutions:

            self.invalid += 1

            return False, (
                "No usable solution."
            )


        # --------------------------------------------------
        # Validate other JSON files
        # --------------------------------------------------

        for json_file in [
            "input_output.json",
            "metadata.json"
        ]:

            try:

                with open(
                    problem_dir / json_file,
                    "r",
                    encoding="utf-8"
                ) as f:

                    json.load(f)

            except Exception as e:

                self.invalid += 1

                return False, (
                    f"{json_file} invalid: {e}"
                )


        # --------------------------------------------------
        # Valid
        # --------------------------------------------------

        self.valid += 1

        return True, "Valid"


    # ======================================================
    # Summary
    # ======================================================

    def summary(self):

        return {
            "valid": self.valid,
            "invalid": self.invalid
        }