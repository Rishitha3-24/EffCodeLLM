"""
dataset_cleaner.py

Cleaning utilities for the APPS dataset.

Responsibilities
----------------
1. Remove whitespace
2. Remove duplicate solutions
3. Remove empty solutions
4. Clean starter code
5. Normalize metadata
6. Prepare clean samples for preprocessing

Author: CodeAlchemist
"""

from __future__ import annotations

import copy
from typing import Dict, List


class DatasetCleaner:
    """
    Cleans APPS dataset samples before preprocessing.
    """

    def __init__(self):

        self.cleaned_samples = 0

        self.removed_duplicates = 0

        self.removed_empty = 0

    # --------------------------------------------------------
    # Text Cleaning
    # --------------------------------------------------------

    @staticmethod
    def clean_text(text: str) -> str:

        if text is None:
            return ""

        return text.strip()

    # --------------------------------------------------------
    # Solution Cleaning
    # --------------------------------------------------------

    def clean_solutions(
        self,
        solutions: List[str]
    ) -> List[str]:

        if solutions is None:
            return []

        cleaned = []

        seen = set()

        for solution in solutions:

            if solution is None:
                continue

            solution = solution.strip()

            if len(solution) == 0:

                self.removed_empty += 1

                continue

            if solution in seen:

                self.removed_duplicates += 1

                continue

            seen.add(solution)

            cleaned.append(solution)

        return cleaned

    # --------------------------------------------------------
    # Starter Code
    # --------------------------------------------------------

    def clean_starter_code(
        self,
        starter_code: str
    ) -> str:

        if starter_code is None:

            return ""

        return starter_code.strip()

    # --------------------------------------------------------
    # Metadata
    # --------------------------------------------------------

    @staticmethod
    def clean_metadata(
        metadata: Dict
    ) -> Dict:

        if metadata is None:
            return {}

        metadata = copy.deepcopy(metadata)

        for key, value in metadata.items():

            if isinstance(value, str):

                metadata[key] = value.strip()

        return metadata

    # --------------------------------------------------------
    # Test Cases
    # --------------------------------------------------------

    @staticmethod
    def clean_testcases(
        testcases: Dict
    ) -> Dict:

        if testcases is None:

            return {}

        return copy.deepcopy(testcases)

    # --------------------------------------------------------
    # Complete Sample Cleaning
    # --------------------------------------------------------

    def clean_sample(
        self,
        sample: Dict
    ) -> Dict:

        cleaned = {

            "problem_id":
                sample["problem_id"],

            "question":
                self.clean_text(
                    sample["question"]
                ),

            "solutions":
                self.clean_solutions(
                    sample["solutions"]
                ),

            "starter_code":
                self.clean_starter_code(
                    sample["starter_code"]
                ),

            "metadata":
                self.clean_metadata(
                    sample["metadata"]
                ),

            "input_output":
                self.clean_testcases(
                    sample["input_output"]
                )

        }

        self.cleaned_samples += 1

        return cleaned

    # --------------------------------------------------------
    # Statistics
    # --------------------------------------------------------

    def statistics(self):

        return {

            "cleaned_samples":
                self.cleaned_samples,

            "removed_duplicates":
                self.removed_duplicates,

            "removed_empty":
                self.removed_empty

        }